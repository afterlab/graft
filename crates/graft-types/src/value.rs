//! Constant values (documents store plain JSON, interpreted against the port type at validation).

use crate::{ArchId, ModelKind, string_id};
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
    /// A model file or, with `ModelRef.folder`, a model folder.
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
    /// The reference names a model folder (`ModelDir<kind>`): `name` is the folder's root-relative
    /// path and `sha256` the content hash over its files.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folder: bool,
    /// Download sources (recipes; product scope).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<ModelSource>,
}

impl ModelRef {
    /// What to tell the user when nothing resolves: the name is a pattern (it holds a `*`: "any
    /// installed file of this kind that matches") for examples and templates, else a file name.
    pub fn not_installed(&self) -> String {
        if self.name.contains('*') {
            format!(
                "no installed {} file matches {}",
                self.kind.as_str(),
                self.name
            )
        } else {
            format!("{} is not installed", self.name)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSource {
    HuggingFace {
        repo: String,
        file: String,
        #[serde(default)]
        revision: Option<String>,
    },
    Url {
        url: String,
    },
    /// A model a plugin declares (`PluginManifest.models`): `graft models download <plugin> <model>`.
    Plugin {
        plugin: String,
        model: String,
    },
}

impl ModelRef {
    /// The port type this reference fits: `ModelDir<kind>` for a folder, else `ModelFile<kind>`.
    pub fn port_type(&self) -> crate::Type {
        if self.folder {
            crate::Type::ModelDir(self.kind.clone())
        } else {
            crate::Type::ModelFile(self.kind.clone())
        }
    }
}

/// A user file (input image, LUT, wildcard bank, painted mask). Saved documents hold paths relative
/// to the document's folder with `/` separators (portable between Linux and Windows); an absolute
/// path exists only in memory until the document is saved, which copies the file next to it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileRef {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
}

impl FileRef {
    /// `path` with `/` separators and without `.` components (a document written on Windows may
    /// carry `\`). Case is preserved.
    pub fn portable_path(path: &str) -> String {
        let parts: Vec<&str> = path
            .split(['/', '\\'])
            .enumerate()
            .filter(|(i, p)| !(*p == "." || (p.is_empty() && *i > 0)))
            .map(|(_, p)| p)
            .collect();
        parts.join("/")
    }

    /// Absolute on any platform: `/x`, `\\x`, `C:/x`, `C:\\x`, `\\\\server\\share`.
    pub fn is_absolute_anywhere(path: &str) -> bool {
        let b = path.as_bytes();
        path.starts_with(['/', '\\'])
            || (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':')
    }

    /// A path a shared document may hold: relative, `/` separators, no `..` and no empty parts.
    pub fn is_portable(path: &str) -> bool {
        !path.is_empty()
            && !Self::is_absolute_anywhere(path)
            && !path.contains('\\')
            && path
                .split('/')
                .all(|p| !p.is_empty() && p != "." && p != "..")
    }

    /// The file on this machine: an absolute path as given, a relative one under `dir` (either
    /// separator).
    pub fn resolve_in(&self, dir: &std::path::Path) -> std::path::PathBuf {
        let p = std::path::Path::new(&self.path);
        if p.is_absolute() {
            return p.to_path_buf();
        }
        let mut out = dir.to_path_buf();
        out.extend(
            Self::portable_path(&self.path)
                .split('/')
                .filter(|s| !s.is_empty()),
        );
        out
    }
}
