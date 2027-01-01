//! What the names of assets in a workflow become, without a run: for the chips under a prompt, for "What the model gets",
//! for `graft validate` and the answers to agents, and for the record of a run (`docs/contracts/core-api.md`, Assets).

use crate::Scope;
use graft_types::*;
use serde::{Deserialize, Serialize};

/// Every prompt with names, and every Asset node.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetReport {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompts: Vec<PromptAssets>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<NodeAsset>,
}

/// The names in the text that one node gets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PromptAssets {
    pub scope: Scope,
    /// The node that gets the text, and its input.
    pub node: NodeId,
    pub port: PortName,
    /// `n_call/n_pos` inside a subgraph's call.
    pub path: String,
    /// The inputs the text was written in: this one, or those of the text nodes wired to it.
    pub written_in: Vec<(Scope, InPortRef)>,
    /// The text with the wildcards drawn, and what the model gets.
    pub text: String,
    pub sent: String,
    pub names: Vec<AssetInPrompt>,
    /// The numbered files the model gets, those that are wired by hand included.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<SentReference>,
    /// The node that takes the files, by its title; the one that reads the text when it takes none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// How many files of each kind it takes; empty: it reads words only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<TakenFiles>,
    /// How many files it takes in all, when that is less than the kinds together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub takes_in_all: Option<usize>,
}

/// How many files of a kind a model takes; no number: as many as there are.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TakenFiles {
    pub kind: FileKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub most: Option<usize>,
}

/// One name in a prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetInPrompt {
    #[serde(flatten)]
    pub asset: NamedAsset,
    pub sent: AssetSent,
    /// One of several a wildcard draws from; with `sent` `nothing` this run drew another one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub one_of: bool,
    /// It stands in a schedule (`[@mira:@tom:0.5]`): the words change during the run, its files hold for all of it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole_run: bool,
    /// What is worth knowing: what was left out and why, or why the run stops.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<AssetNote>,
}

/// An Asset node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NodeAsset {
    pub scope: Scope,
    pub node: NodeId,
    pub path: String,
    #[serde(flatten)]
    pub asset: NamedAsset,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<AssetNote>,
}

/// What a name of the table means, and what became of each file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NamedAsset {
    pub name: String,
    pub id: AssetId,
    pub version: u32,
    pub kind: AssetKind,
    pub files: Vec<AssetFileUse>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AssetLoraUse>,
    /// The library has a newer version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newer: Option<u32>,
    /// The library calls it something else now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now_called: Option<String>,
    /// The files come from the workflow, which brings them along.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_workflow: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetFileUse {
    pub label: String,
    pub kind: FileKind,
    pub sha256: Sha256,
    /// The model or a node gets it.
    pub used: bool,
    /// What the text calls it: `<Picture 1>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_as: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetLoraUse {
    pub name: String,
    pub sha256: Sha256,
    pub strength: f64,
    pub used: bool,
    /// The workflow loads it itself, with its own strength.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wired: bool,
}

/// What stands for the asset in a prompt.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AssetSent {
    /// Files, as references.
    Files,
    /// Its description, because the model reads words only or takes none of its files.
    Description,
    /// The content of its text.
    Text,
    /// Its name as a word.
    Name,
    #[default]
    Nothing,
}

/// A numbered file of a prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SentReference {
    pub kind: FileKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_as: Option<String>,
    /// `mira` and `face`; both absent for a file that is wired by hand and belongs to no name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// Wired in the workflow.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wired: bool,
}

/// A sentence with its code, as a diagnostic of the same code says it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetNote {
    pub code: String,
    pub message: String,
    /// The run does not start.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stops: bool,
}

impl AssetReport {
    pub fn is_empty(&self) -> bool {
        self.prompts.is_empty() && self.nodes.is_empty()
    }

    /// The assets whose files, words or LoRAs a run uses.
    pub fn used(&self) -> std::collections::BTreeSet<AssetId> {
        let prompts = self.prompts.iter().flat_map(|p| &p.names);
        let sent = prompts.filter(|n| n.sent != AssetSent::Nothing);
        sent.map(|n| &n.asset)
            .chain(self.nodes.iter().map(|n| &n.asset))
            .map(|a| a.id.clone())
            .collect()
    }
}
