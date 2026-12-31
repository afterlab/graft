//! The cards of the model library (`PluginManifest.cards`): one model as a person looks for it, with the plugin's declared
//! models ([`crate::DeclaredModel`]) as its versions. Plain data; what a card needs and what fits this machine is worked
//! out by `graft-core`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelCard {
    /// Unique within the plugin.
    pub id: String,
    pub title: String,
    /// Who made the model.
    pub maker: String,
    /// `pictures`, `video`, `music`, `speech`, `language`, `upscale`, `control` or `3d`; one this Graft does not know
    /// is shown under Other.
    pub section: String,
    /// What it is good for, in one line.
    pub summary: String,
    /// More words people search for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// The best first.
    pub versions: Vec<CardVersion>,
    /// More to download for it: ids of declared models, as in [`CardVersion::models`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extras: Vec<String>,
    /// The shipped workflow that uses it (`list_templates`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// Shown first.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pick: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardVersion {
    /// `int8`, `Q4`, `clone a voice, 1.7B`.
    pub label: String,
    /// The declared models it is made of: an id of the same plugin, or `<plugin>/<id>`. A pair is in the same order in
    /// every version.
    pub models: Vec<String>,
    /// Never recommended by itself: an older release, or one that does another job.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_hand: bool,
}

/// `(plugin, id)` of a model a card of `plugin` names.
pub fn card_model<'a>(plugin: &'a str, name: &'a str) -> (&'a str, &'a str) {
    name.split_once('/').unwrap_or((plugin, name))
}
