//! The user's approval settings (config `[approvals]`): per kind of request, Ask (the default: the
//! app asks every time, unless a remembered approval answers) or Allow (approved without a question).
//! Preferences > Agents and Approvals writes them. A request an agent made over MCP follows the agents row
//! alone, whatever its kind, so allowing your own model downloads never lets an agent download.
//! Side-effect nodes ask only for an agent's runs (the agents row); your own runs perform them.

use crate::ApprovalKindTag;
use graft_graph::Origin;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    #[default]
    Ask,
    Allow,
}

/// `[approvals]`: one mode per row of Preferences > Agents and Approvals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalsSection {
    /// Installing a plugin from git (and updating, pinning or syncing one).
    #[serde(default)]
    pub install_plugin: ApprovalMode,
    /// Downloading models a plugin declares.
    #[serde(default)]
    pub download: ApprovalMode,
    /// Building a Python environment (the first-run setup and rebuilds a run needs).
    #[serde(default)]
    pub sync_environment: ApprovalMode,
    /// Anything an agent asks for over MCP: downloads, installs, environment builds, runs with save nodes, changes to
    /// assets that are asked about, reading them.
    #[serde(default)]
    pub agent_actions: ApprovalMode,
}

/// The rows of Preferences > Agents and Approvals, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalRow {
    InstallPlugin,
    Download,
    SyncEnvironment,
    AgentActions,
}

impl ApprovalRow {
    pub const ALL: [ApprovalRow; 4] = [
        Self::InstallPlugin,
        Self::Download,
        Self::SyncEnvironment,
        Self::AgentActions,
    ];

    /// The config key.
    pub fn key(self) -> &'static str {
        match self {
            Self::InstallPlugin => "install_plugin",
            Self::Download => "download",
            Self::SyncEnvironment => "sync_environment",
            Self::AgentActions => "agent_actions",
        }
    }
}

impl ApprovalsSection {
    pub fn get(&self, row: ApprovalRow) -> ApprovalMode {
        match row {
            ApprovalRow::InstallPlugin => self.install_plugin,
            ApprovalRow::Download => self.download,
            ApprovalRow::SyncEnvironment => self.sync_environment,
            ApprovalRow::AgentActions => self.agent_actions,
        }
    }

    pub fn set(&mut self, row: ApprovalRow, mode: ApprovalMode) {
        match row {
            ApprovalRow::InstallPlugin => self.install_plugin = mode,
            ApprovalRow::Download => self.download = mode,
            ApprovalRow::SyncEnvironment => self.sync_environment = mode,
            ApprovalRow::AgentActions => self.agent_actions = mode,
        }
    }

    /// The row that decides a request of this kind from this origin, if any.
    pub(crate) fn row_for(tag: ApprovalKindTag, origin: &Origin) -> Option<ApprovalRow> {
        if tag.only_the_user() {
            return None;
        }
        // In the assistant's chat it is a program of another vendor that reads: only the user answers for that.
        if tag == ApprovalKindTag::AssetRead
            && matches!(origin, Origin::Mcp { client } if client == crate::ASSISTANT)
        {
            return None;
        }
        if matches!(origin, Origin::Mcp { .. }) {
            return Some(ApprovalRow::AgentActions);
        }
        match tag {
            ApprovalKindTag::InstallPlugin => Some(ApprovalRow::InstallPlugin),
            ApprovalKindTag::Download => Some(ApprovalRow::Download),
            ApprovalKindTag::SyncEnvironment => Some(ApprovalRow::SyncEnvironment),
            _ => None,
        }
    }

    /// True when the user set the deciding row to Allow.
    pub fn allows(&self, tag: ApprovalKindTag, origin: &Origin) -> bool {
        Self::row_for(tag, origin).is_some_and(|row| self.get(row) == ApprovalMode::Allow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ASSISTANT, ApprovalKind, AssetAction};

    #[test]
    fn what_is_read_of_the_assets_goes_out_only_after_an_answer() {
        let from = |client: &str| Origin::Mcp {
            client: client.into(),
        };
        let open = ApprovalsSection {
            agent_actions: ApprovalMode::Allow,
            ..Default::default()
        };
        let read = ApprovalKind::AssetRead {
            agent: "Claude Agent".into(),
            goes_to: Some("Anthropic".into()),
            name: None,
            files: Vec::new(),
        };
        // A client connected by hand follows its row; in the assistant's chat no setting answers.
        assert!(open.allows(read.tag(), &from("claude-code")));
        assert!(!open.allows(read.tag(), &from(ASSISTANT)));
        assert!(!ApprovalsSection::default().allows(read.tag(), &from("claude-code")));
        assert!(!read.keeps(true), "a yes ends with the chat");
        let gone = ApprovalKind::AssetChange {
            action: AssetAction::Delete,
            name: "mira".into(),
            asset: "a1".into(),
            files: Vec::new(),
        };
        assert!(open.allows(gone.tag(), &from(ASSISTANT)));
        assert!(!ApprovalsSection::default().allows(gone.tag(), &from(ASSISTANT)));
        assert!(gone.keeps(true) && !gone.keeps(false));
    }

    #[test]
    fn a_setting_allows_many_runs_but_nothing_to_runs_of_the_user() {
        use crate::RunsQuestion::*;
        let assistant = Origin::Mcp {
            client: ASSISTANT.into(),
        };
        let open = ApprovalsSection {
            agent_actions: ApprovalMode::Allow,
            ..Default::default()
        };
        let runs = |action| ApprovalKind::Runs {
            action,
            count: 9,
            workflow: "Fox".into(),
        };
        assert!(open.allows(runs(Start).tag(), &assistant));
        assert!(!ApprovalsSection::default().allows(runs(Start).tag(), &assistant));
        for action in [Cancel, First, FreeMemory] {
            let tag = runs(action).tag();
            assert!(tag.only_the_user() && !open.allows(tag, &assistant));
        }
        let results = ApprovalKind::ResultRead {
            agent: "Codex".into(),
            goes_to: Some("OpenAI".into()),
        };
        assert!(!open.allows(results.tag(), &assistant));
        for kind in [runs(Start), runs(Cancel), results] {
            assert!(!kind.keeps(true), "{kind:?} is asked anew");
            assert!(
                kind.tag()
                    .as_str()
                    .parse::<crate::ApprovalKindTag>()
                    .is_err()
            );
        }
    }
}
