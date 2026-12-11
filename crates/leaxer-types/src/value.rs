//! Constant values (documents store plain JSON, interpreted against the port type at validation).

use crate::{string_id, ArchId, ModelKind};
use serde::{Deserialize, Serialize};

string_id!(
    /// Lower-case hex SHA-256 of a file (64 chars). Interoperable with community hashes.
    Sha256
);

/// The typed interpretation of a constant input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ConstValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Seed(SeedSpec),
    ModelFile(ModelRef),
    File(FileRef),
    List(Vec<ConstValue>),
}

/// `{ "mode": "random", "value": 0 }`. `value < 2^53` so JSON stays exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SeedSpec {
    pub mode: SeedMode,
    pub value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SeedMode {
    Fixed,
    Random,
    Increment,
}

/// A model file referenced by content hash plus a friendly name (and optional download sources).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRef {
    /// Canonical identity. Absent until the file was hashed; resolution then falls back to `name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// Friendly name, e.g. `sdxl-vpred.safetensors`. Never an absolute path.
    pub name: String,
    pub kind: ModelKind,
    /// Detected architecture, cached in the document so it types offline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Download sources (recipes; product scope).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<ModelSource>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSource {
    HuggingFace { repo: String, file: String, #[serde(default)] revision: Option<String> },
    Url { url: String },
}

/// A user file (input image, LUT, wildcard bank, painted mask). Relative paths resolve against
/// the document's input directory.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileRef {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
}
