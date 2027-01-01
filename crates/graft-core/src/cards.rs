//! The model library at the API level (`docs/contracts/core-api.md` §8): every model as a person looks for it
//! ([`graft_types::ModelCard`]), with what this machine makes of it.

use graft_types::{LicenseInfo, LicenseTerms};
use serde::{Deserialize, Serialize};

/// The section of a model that has no card, and of a card whose section this Graft does not know.
pub const OTHER_SECTION: &str = "other";

/// One model of the library. A declared model no card names has a card of its own, in the section `other`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelCardInfo {
    /// The plugin the card comes from.
    pub plugin: String,
    /// Unique within the plugin.
    pub id: String,
    pub title: String,
    /// Who made the model; for a model without a card its plugin's title.
    pub maker: String,
    /// `pictures`, `video`, `music`, `speech`, `language`, `upscale`, `control`, `3d` or `other`.
    pub section: String,
    /// What it is good for, in one line. May be empty for a model without a card.
    pub summary: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Shown first.
    #[serde(default)]
    pub pick: bool,
    /// At least one, the best first.
    pub versions: Vec<CardVersionInfo>,
    /// The index in `versions` of the one for this machine.
    pub recommended: usize,
    /// More to download for it.
    #[serde(default)]
    pub extras: Vec<CardModel>,
    /// One of its versions is installed.
    pub installed: bool,
    /// Its workflow runs with what is here, be it with a file of the user's own.
    pub ready: bool,
    /// Something of it is downloading now.
    pub downloading: bool,
    /// The recommended version or a part of it needs accepted terms and a Hugging Face token, and none is stored.
    pub needs_token: bool,
    /// The licence of the recommended version; [`LicenseInfo::sentence`] says it in plain words.
    #[serde(default)]
    pub license: Option<LicenseInfo>,
    /// The strictest of the recommended version and its parts; `None` when one does not say.
    #[serde(default)]
    pub terms: Option<LicenseTerms>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardVersionInfo {
    pub label: String,
    /// What it is made of: one file, or a pair that runs one after the other.
    pub models: Vec<CardModel>,
    /// What else its workflow needs (a text encoder, a VAE), as chosen for this machine.
    pub parts: Vec<CardModel>,
    /// The shipped workflow to try it with (`list_templates`).
    #[serde(default)]
    pub template: Option<String>,
    /// The size of `models`.
    pub bytes: u64,
    /// Still to download for `models` and `parts` together.
    pub download_bytes: u64,
    /// The card memory it fits by the rule for every choice of a size: its largest file takes three quarters. Not measured.
    pub card_bytes: u64,
    pub fit: Fit,
    /// In a few words, for the recommended one why it is ("the best that fits your RTX 4090 (24 GB)"), for another size
    /// what speaks for or against it. May be empty.
    #[serde(default)]
    pub why: String,
    /// An older release, or one that does another job: never recommended by itself.
    #[serde(default)]
    pub by_hand: bool,
    pub installed: bool,
    /// Inputs of the workflow no pack names a file for, by the node's title.
    #[serde(default)]
    pub missing: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    /// The card holds it.
    Fits,
    /// Part of it waits in memory, so it runs slower.
    Slower,
    /// Graft found no graphics card, and this one is small enough for the processor: slow, but it works.
    Processor,
    /// Graft found no graphics card, and on the processor this one would take hours.
    NoCard,
}

/// A declared model on a card (`download_models` takes `plugin` and `model`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardModel {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub bytes: u64,
    /// Without what an earlier download left here; 0 when it is installed.
    pub left_bytes: u64,
    /// The name in `list_models` of the file that does its job: it, or for a part another one that fits.
    #[serde(default)]
    pub installed: Option<String>,
    #[serde(default)]
    pub downloading: bool,
    #[serde(default)]
    pub needs_token: bool,
    #[serde(default)]
    pub license: Option<LicenseInfo>,
    /// A page with the source and its terms.
    #[serde(default)]
    pub page: Option<String>,
}
