//! Downloads, plugin installs from git and environment builds ask first; so do an agent's runs with
//! side-effect nodes (your own runs from the app or the command line perform them). Pickle model files
//! (`.pt`, `.pth`, `.ckpt`, `.bin`) load like any other model and ask nothing. Policy (normative
//! prose: `docs/contracts/mcp-cli.md` §2 Approvals):
//!
//! 1. **App engine** (GUI): the app shows the request and waits; the user approves or denies, and may
//!    tick "remember".
//! 2. **Remembered approvals** persist in `<data>/approvals.json` per (kind tag, subject hash) and are
//!    honoured by every engine, headless included. Only the app UI writes them.
//! 3. **The user's own CLI invocation** may grant consent: `graft run --approve <kind>[=<subject>]`
//!    puts [`ApprovalGrant`]s into `RunRequest.approvals`; a headless engine honours them only when the
//!    request's origin is `Origin::Cli`, for that invocation only (never persisted).
//! 4. **Everything else on a headless engine is denied** with an explanation, headless MCP included:
//!    MCP requests cannot carry grants (MCP has no approval input; grants with an MCP origin are
//!    ignored). Preferences > Agents and Approvals (`approval_policy.rs`) can allow a kind without a question.
//!
//! 5. **A program of another vendor in the assistant's chat** (`AgentTool`, `AgentAccount`): only the user's own answer in
//!    the app counts. No setting, no grant; a tool is asked every time, the notice about the account once.
//! 6. **Assets** (`AssetChange`, `AssetRead`): deleting an asset, and removing or replacing its files, asks like any other
//!    agent request. Reading asks only for programs whose answers leave Graft: an MCP client follows "Agent actions", a
//!    program in the assistant's chat only the user's own answer. A yes to reading lasts for the chat and is never kept.
//!
//! 7. **Model files brought in by an agent** (`ImportModel`): only the user's own answer in the app counts, every time.
//!
//! 8. **Runs** (`Runs`, since 0.1.6): the Assistant asks before it starts many runs at once (`MANY_RUNS`), which "Agent
//!    actions" can allow. An agent that cancels runs of the user, puts its own before them or frees memory they wait for
//!    asks every time, and only the user's own answer in the app counts.
//! 9. **Results an agent did not make** (`ResultRead`, since 0.1.6): a program of another vendor in the assistant's chat
//!    asks once per chat; only the user's own answer counts and it is never kept. An MCP client is not asked.
//!
//! 10. **Plugin code out of a workflow bundle** (`InstallFromBundle`, since 0.1.7), when its repository cannot be reached:
//!     only the user's own answer in the app counts, every time, whoever asks.
//!
//! 11. **Files a program brings in** (`FileUse`, since 0.1.7): a program of another vendor in the assistant's chat asks once
//!     per file or folder and chat before an edit or a run of it names one that is new to the workflow; only the user's own
//!     answer counts and it is never kept. Neither the model on this PC nor an MCP client is asked.
//! 12. **Side effects** (`SideEffect`): a remembered yes is for the node, its effect, the sites and the files that go there.
//!     One for an address that only the run knows is not remembered.
//!
//! Origins are what the client says it is; they are policy for well-behaved clients, not a security
//! boundary (any process of the user can run `graft` itself).

use graft_graph::Origin;
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ApprovalRequest {
    pub id: String,
    pub kind: ApprovalKind,
    pub summary: String,
    #[serde(default)]
    pub details: serde_json::Value,
    pub origin: Origin,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ApprovalKind {
    Download {
        url_or_repo: String,
        bytes: Option<u64>,
        /// The licence the files come under (name and what the user agrees to), shown before consent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        license: Option<String>,
        /// A page with the source and its terms.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        link: Option<String>,
        /// The source is gated: the user's Hugging Face token (from the OS keychain) is used.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        gated: bool,
    },
    InstallPlugin {
        name: String,
    },
    SyncEnvironment {
        env: String,
    },
    SideEffect {
        node: String,
        effect: String,
        /// The sites it goes to, as far as the workflow names them. Added in 0.1.7, like the next two.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sites: Vec<String>,
        /// The user's files and assets that go there, or that something is made of.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        files: Vec<String>,
        /// An address that only the run knows is among them: a yes is for this run alone.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        at_run: bool,
    },
    /// The program that answers in the assistant's chat (`Claude Agent`, `Codex`) asks for one of its own tools: a
    /// command, a file, a web page. Always a question, once each: no setting and no remembered answer allows it.
    AgentTool {
        agent: String,
        /// `run a command on this PC`.
        wants: String,
        /// The whole command, file or address.
        detail: String,
    },
    /// The first message to such a program: what the user writes goes to its vendor. Asked once; a yes is remembered,
    /// and no setting gives it.
    AgentAccount {
        agent: String,
        /// Where the messages go, as a sentence.
        notice: String,
    },
    /// An agent renames the file of a saved workflow (`tidy_workflow`): its tab shows the file's name, and a rename is
    /// no edit that Undo takes back.
    RenameFile {
        /// The file as it is now, and the one it becomes.
        from: String,
        to: String,
    },
    /// An agent moves model files to the system's trash (`trash_models`). Always a question, unless the person lets
    /// agents do everything.
    TrashModels {
        title: String,
        bytes: u64,
    },
    /// An agent brings a model file of the user's into Graft's model folders (`import_model`). Always a question, and only
    /// the user's own answer counts: a move takes a file from its place. Added in 0.1.6.
    ImportModel {
        /// The file as it is now, links followed, and the one it becomes.
        from: String,
        to: String,
        bytes: u64,
        how: crate::ImportHow,
        /// The file can run code when it is loaded.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        can_run_code: bool,
    },
    /// An agent deletes an asset of the user's library, or removes or replaces files of one (`edit_asset`). The request's
    /// `details` have what a card draws: `asset` (its id), `files` (label, kind, sha256) and `used_by` (titles).
    AssetChange {
        action: AssetAction,
        /// The asset's name, and its id, for it may be called something else later.
        name: String,
        asset: String,
        /// The labels of the files that go; empty when all of it does.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        files: Vec<String>,
    },
    /// A program that is not the model on this PC wants to read of the user's assets. `details` have `asset`, `files` and
    /// `texts` (label, text): exactly what a yes sends.
    AssetRead {
        /// `Claude Agent`, or the name of an MCP client.
        agent: String,
        /// Where it goes (`Anthropic`); none when Graft does not know.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        goes_to: Option<String>,
        /// The one asset whose pictures and texts it wants; none: the list of all (names, types, tags, short descriptions).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// The labels of what it would get of that asset.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        files: Vec<String>,
    },
    /// A plugin's repository cannot be reached and the workflow's bundle has a copy of its code. Always a question, and
    /// only the user's own answer counts. Added in 0.1.7.
    InstallFromBundle {
        /// The plugin.
        name: String,
        bundle: String,
        /// Where the code would come from otherwise, and did not.
        source: String,
    },
    /// An agent starts many runs, or does something to runs of the user. Added in 0.1.6.
    Runs {
        action: RunsQuestion,
        /// How many runs: those it starts, or those of the user it is about.
        count: u32,
        /// The title of their workflow; of the first when there are several.
        workflow: String,
    },
    /// A program of another vendor in the assistant's chat wants to see results it did not make. A yes holds for the chat.
    /// Added in 0.1.6.
    ResultRead {
        /// `Claude Agent`.
        agent: String,
        /// Where it goes (`Anthropic`); none when Graft does not know.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        goes_to: Option<String>,
    },
    /// A program of another vendor in the assistant's chat brings a file or folder into the workflow that is not in it, nor
    /// beside it, attached, or a result of its own. A yes holds for the chat. Added in 0.1.7.
    FileUse {
        /// `Claude Agent`.
        agent: String,
        /// Where what comes of it goes (`Anthropic`); none when Graft does not know.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        goes_to: Option<String>,
        /// The full path; for a path that only the run puts together, what it is made of.
        file: String,
    },
}

/// What an agent does with runs that is asked about first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunsQuestion {
    /// Starts more runs with one call than [`crate::MANY_RUNS`].
    Start,
    /// Cancels runs of the user.
    Cancel,
    /// Puts its own runs before waiting ones of the user.
    First,
    /// Frees memory while runs of the user wait, which may load their models again.
    FreeMemory,
}

impl RunsQuestion {
    fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Cancel => "cancel",
            Self::First => "first",
            Self::FreeMemory => "free_memory",
        }
    }
}

/// What an agent does to an asset that is asked about first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssetAction {
    Delete,
    RemoveFiles,
    ReplaceFiles,
}

impl AssetAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Delete => "delete",
            Self::RemoveFiles => "remove_files",
            Self::ReplaceFiles => "replace_files",
        }
    }
}

/// The kind of an approval without its subject: the CLI flag value and half of the remembered key.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalKindTag {
    Download,
    InstallPlugin,
    SyncEnvironment,
    SideEffect,
    AgentTool,
    AgentAccount,
    RenameFile,
    TrashModels,
    ImportModel,
    AssetChange,
    AssetRead,
    /// Many runs of an agent's own.
    Runs,
    /// Something an agent does to runs of the user.
    UserRuns,
    ResultRead,
    InstallFromBundle,
    FileUse,
}

impl ApprovalKindTag {
    /// A question about a program of another vendor in the assistant's chat, a file that leaves its place, the user's runs or code out of a bundle: only
    /// the user's own answer counts, never a setting, a grant of the command line or (but for the account) an earlier
    /// answer.
    pub fn only_the_user(self) -> bool {
        matches!(
            self,
            Self::AgentTool
                | Self::AgentAccount
                | Self::ImportModel
                | Self::UserRuns
                | Self::ResultRead
                | Self::InstallFromBundle
                | Self::FileUse
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Download => "download",
            Self::InstallPlugin => "install_plugin",
            Self::SyncEnvironment => "sync_environment",
            Self::SideEffect => "side_effect",
            Self::AgentTool => "agent_tool",
            Self::AgentAccount => "agent_account",
            Self::RenameFile => "rename_file",
            Self::TrashModels => "trash_models",
            Self::ImportModel => "import_model",
            Self::AssetChange => "asset_change",
            Self::AssetRead => "asset_read",
            Self::Runs => "runs",
            Self::UserRuns => "user_runs",
            Self::ResultRead => "result_read",
            Self::InstallFromBundle => "install_from_bundle",
            Self::FileUse => "file_use",
        }
    }
}

impl fmt::Display for ApprovalKindTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ApprovalKindTag {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "download" => Self::Download,
            "install_plugin" => Self::InstallPlugin,
            "sync_environment" => Self::SyncEnvironment,
            "side_effect" => Self::SideEffect,
            "rename_file" => Self::RenameFile,
            "trash_models" => Self::TrashModels,
            _ => return Err(format!("unknown approval kind {s:?}")),
        })
    }
}

impl ApprovalKind {
    pub fn tag(&self) -> ApprovalKindTag {
        match self {
            Self::Download { .. } => ApprovalKindTag::Download,
            Self::InstallPlugin { .. } => ApprovalKindTag::InstallPlugin,
            Self::SyncEnvironment { .. } => ApprovalKindTag::SyncEnvironment,
            Self::SideEffect { .. } => ApprovalKindTag::SideEffect,
            Self::AgentTool { .. } => ApprovalKindTag::AgentTool,
            Self::AgentAccount { .. } => ApprovalKindTag::AgentAccount,
            Self::RenameFile { .. } => ApprovalKindTag::RenameFile,
            Self::TrashModels { .. } => ApprovalKindTag::TrashModels,
            Self::ImportModel { .. } => ApprovalKindTag::ImportModel,
            Self::AssetChange { .. } => ApprovalKindTag::AssetChange,
            Self::AssetRead { .. } => ApprovalKindTag::AssetRead,
            Self::Runs {
                action: RunsQuestion::Start,
                ..
            } => ApprovalKindTag::Runs,
            Self::Runs { .. } => ApprovalKindTag::UserRuns,
            Self::ResultRead { .. } => ApprovalKindTag::ResultRead,
            Self::InstallFromBundle { .. } => ApprovalKindTag::InstallFromBundle,
            Self::FileUse { .. } => ApprovalKindTag::FileUse,
        }
    }

    /// Whether a yes is kept for next time, when the user was shown "remember" and answered `asked`.
    pub fn keeps(&self, asked: bool) -> bool {
        match self.tag() {
            ApprovalKindTag::AgentTool
            | ApprovalKindTag::TrashModels
            | ApprovalKindTag::ImportModel
            | ApprovalKindTag::AssetRead
            | ApprovalKindTag::Runs
            | ApprovalKindTag::UserRuns
            | ApprovalKindTag::ResultRead
            | ApprovalKindTag::InstallFromBundle
            | ApprovalKindTag::FileUse => false,
            ApprovalKindTag::SideEffect => {
                asked && !matches!(self, Self::SideEffect { at_run: true, .. })
            }
            ApprovalKindTag::AgentAccount => true,
            _ => asked,
        }
    }

    /// What a CLI grant names: for a side effect the node and its effect, for everything else the subject.
    pub fn granted(&self) -> String {
        match self {
            Self::SideEffect { node, effect, .. } => format!("{node}:{effect}"),
            other => other.subject(),
        }
    }

    /// What the approval is about: the URL or repo, plugin name or environment; for a side effect the node, its effect, the
    /// sites and the files. The remembered key stores its hash.
    pub fn subject(&self) -> String {
        match self {
            Self::Download { url_or_repo, .. } => url_or_repo.clone(),
            Self::InstallPlugin { name } => name.clone(),
            Self::SyncEnvironment { env } => env.clone(),
            Self::SideEffect {
                node,
                effect,
                sites,
                files,
                ..
            } => serde_json::json!([node, effect, sites, files]).to_string(),
            Self::AgentTool { agent, detail, .. } => format!("{agent}:{detail}"),
            Self::AgentAccount { agent, .. } => agent.clone(),
            Self::RenameFile { from, to } => format!("{from}:{to}"),
            Self::TrashModels { title, .. } => title.clone(),
            Self::ImportModel { from, to, .. } => format!("{from}:{to}"),
            Self::AssetChange {
                action,
                asset,
                files,
                ..
            } => format!("{}:{asset}:{}", action.as_str(), files.join(",")),
            Self::AssetRead { agent, name, .. } => {
                format!("{agent}:{}", name.as_deref().unwrap_or("*"))
            }
            Self::Runs {
                action, workflow, ..
            } => format!("{}:{workflow}", action.as_str()),
            Self::ResultRead { agent, .. } => agent.clone(),
            Self::InstallFromBundle { name, bundle, .. } => format!("{name}:{bundle}"),
            Self::FileUse { agent, file, .. } => format!("{agent}:{file}"),
        }
    }
}

/// Consent given by the user's own command line (`--approve <kind>[=<subject>]`). `subject: None`
/// covers every subject of that kind for this one invocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ApprovalGrant {
    pub kind: ApprovalKindTag,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
}

impl ApprovalGrant {
    pub fn covers(&self, kind: &ApprovalKind) -> bool {
        self.kind == kind.tag() && self.subject.as_deref().is_none_or(|s| s == kind.granted())
    }
}

impl FromStr for ApprovalGrant {
    type Err = String;
    /// `side_effect`, `download=<url or repo>`, `sync_environment=torch`.
    fn from_str(s: &str) -> Result<Self, String> {
        let (kind, subject) = match s.split_once('=') {
            Some((k, v)) => (k, Some(v.to_owned())),
            None => (s, None),
        };
        Ok(Self {
            kind: kind.parse()?,
            subject,
        })
    }
}

/// One entry of `<data>/approvals.json`, written only by the app when the user ticks "remember".
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RememberedApproval {
    pub kind: ApprovalKindTag,
    /// blake3 of `ApprovalKind::subject()`; the subject itself is not stored.
    pub subject_hash: String,
    /// The request summary shown when it was approved (for the settings list).
    pub summary: String,
    /// RFC 3339 time of the decision.
    pub decided_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// `remember` persists per (kind, subject hash).
    Approved {
        remember: bool,
    },
    Denied {
        reason: Option<String>,
    },
}
