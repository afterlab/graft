//! Assets: a name with one or more files (a character with a face, a side view and a voice; a place; a song; a text)
//! in the user's own library, usable in every workflow. Normative prose: `docs/contracts/core-api.md`, section Assets.
//!
//! These are the shapes of the item files, of the calls (`EngineApi::assets`) and of the table a workflow holds.
//! How a name is written and found in a text is in [`crate::asset_names`].

use crate::{Sha256, string_id};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

/// `format` and `version` of an item file.
pub const ASSET_FORMAT: &str = "graft.asset";
pub const ASSET_FORMAT_VERSION: u32 = 1;
/// Files from this size on are offered as "Keep where it is".
pub const LINK_FROM_BYTES: u64 = 500_000_000;
/// The largest file that counts as a text.
pub const MAX_TEXT_BYTES: u64 = 1_000_000;

/// The opaque kind of a whole asset on a wire (`Opaque<graft.asset>`): the Asset node's output, taken by the reference
/// nodes that declare a socket for it. The compiler puts the files in its place, so no such value exists in a run.
pub const WHOLE_ASSET_KIND: &str = "graft.asset";

string_id!(
    /// Asset id: `as_` and the 32 hex digits of a UUIDv7. It never changes, whatever the asset is called.
    AssetId
);

impl AssetId {
    /// The id is also a file name, so nothing else passes.
    pub fn is_valid(s: &str) -> bool {
        s.strip_prefix("as_").is_some_and(|h| {
            h.len() == 32 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        })
    }
}

/// What an asset is, a word for finding it and for what a prompt calls it by default.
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
pub enum AssetKind {
    Character,
    Place,
    Object,
    Style,
    Picture,
    Video,
    Sound,
    Text,
    Other,
}

impl AssetKind {
    pub const ALL: [Self; 9] = [
        Self::Character,
        Self::Place,
        Self::Object,
        Self::Style,
        Self::Picture,
        Self::Video,
        Self::Sound,
        Self::Text,
        Self::Other,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::Place => "place",
            Self::Object => "object",
            Self::Style => "style",
            Self::Picture => "picture",
            Self::Video => "video",
            Self::Sound => "sound",
            Self::Text => "text",
            Self::Other => "other",
        }
    }

    /// What a prompt calls the asset when the user wrote nothing ("the person").
    pub fn default_called(self) -> Option<&'static str> {
        match self {
            Self::Character => Some("the person"),
            Self::Place => Some("the place"),
            Self::Object => Some("the object"),
            Self::Style => Some("the style"),
            _ => None,
        }
    }
}

impl std::fmt::Display for AssetKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AssetKind {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let all = Self::ALL.map(Self::as_str).join(", ");
        Self::ALL
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| format!("{s:?} is no type of asset; there are {all}"))
    }
}

/// What a file is by its content (its ending does not count).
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
pub enum FileKind {
    Picture,
    Video,
    Sound,
    Text,
    Other,
}

impl FileKind {
    pub fn as_str(self) -> &'static str {
        AssetKind::from(self).as_str()
    }
}

impl From<FileKind> for AssetKind {
    fn from(k: FileKind) -> Self {
        match k {
            FileKind::Picture => Self::Picture,
            FileKind::Video => Self::Video,
            FileKind::Sound => Self::Sound,
            FileKind::Text => Self::Text,
            FileKind::Other => Self::Other,
        }
    }
}

/// An asset with all its versions, as `<data>/assets/items/<id>.json` holds it. Unknown fields are kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Asset {
    pub format: String,
    pub version: u32,
    pub id: AssetId,
    /// One more with every change; a change names the revision it was made on.
    pub rev: u64,
    pub name: String,
    pub kind: AssetKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub made: String,
    pub changed: String,
    /// The last run that used it (written at most once a minute, without a new `rev`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used: Option<String>,
    /// The version a new use takes.
    pub current: u32,
    /// The highest version number ever given: a number is never given twice, also after an Undo.
    #[serde(default)]
    pub last: u32,
    /// Descriptions of pictures for people who do not see them, by SHA-256.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub alt: BTreeMap<String, String>,
    pub versions: Vec<AssetVersion>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

/// What changes a result: files, labels, order, the words a prompt uses. Never changed once made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetVersion {
    pub n: u32,
    pub made: String,
    /// What a prompt calls it ("the woman"); empty: the default of the type.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub called: String,
    /// What stands in for the files with a model that reads words only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub files: Vec<AssetFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AssetLora>,
    /// Who made it, when it was not the user by hand ("the Assistant, from this chat").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made_by: Option<String>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetFile {
    /// Unique in its asset: `face` in `@mira.face`.
    pub label: String,
    pub kind: FileKind,
    pub sha256: Sha256,
    pub bytes: u64,
    pub mime: String,
    /// The file name, safe on every system.
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// A video: whether it has a sound track (absent: not known).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_sound: Option<bool>,
    /// What is said in a sound or a video.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<String>,
    /// The file stays where the user has it; the library holds no copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<AssetLink>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

/// Where a linked file is, and how it looked when its SHA-256 was taken.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetLink {
    pub path: PathBuf,
    pub size: u64,
    /// Seconds since 1970 with nine decimals.
    pub mtime: String,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

/// A LoRA the asset points to. The file stays in the Model library and is never copied or exported.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetLora {
    pub sha256: Sha256,
    pub name: String,
    /// The architecture it was trained for (`qwen_image`); it applies to models of that family only.
    pub family: String,
    #[serde(default = "full")]
    pub strength: f64,
    /// Its trigger words.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub words: String,
    /// The page it came from, for someone who does not have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

fn full() -> f64 {
    1.0
}

impl Asset {
    pub fn version_no(&self, n: u32) -> Option<&AssetVersion> {
        self.versions.iter().find(|v| v.n == n)
    }

    /// The version a new use takes (every readable item has it).
    pub fn now(&self) -> Option<&AssetVersion> {
        self.version_no(self.current)
    }

    /// The entry of a workflow's `assets` table for version `n`.
    pub fn binding(&self, n: u32) -> Option<AssetBinding> {
        let v = self.version_no(n)?;
        Some(AssetBinding {
            id: self.id.clone(),
            version: n,
            kind: self.kind,
            files: v
                .files
                .iter()
                .map(|f| BoundFile {
                    label: f.label.clone(),
                    kind: f.kind,
                    sha256: f.sha256.clone(),
                    path: None,
                    extra: Map::new(),
                })
                .collect(),
            called: None,
            description: None,
            loras: Vec::new(),
            extra: Map::new(),
        })
    }
}

/// One name in the `assets` table of a workflow: which asset and version it means, by identity and content and not
/// by name. `called`, `description`, `loras` and the files' `path` are there only when the workflow brings the asset along.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetBinding {
    pub id: AssetId,
    pub version: u32,
    pub kind: AssetKind,
    pub files: Vec<BoundFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub called: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AssetLora>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BoundFile {
    pub label: String,
    pub kind: FileKind,
    pub sha256: Sha256,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

// --- calls ---------------------------------------------------------------------------------------------------------

/// Where a file of an asset comes from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum FileSource {
    /// One the asset has already, in any of its versions.
    Keep { sha256: Sha256 },
    /// A file on this computer. It is copied, or with `link` stays where it is.
    Path {
        path: PathBuf,
        #[serde(default)]
        link: bool,
    },
}

/// One file of the list an [`AssetEdit`] or a [`NewAsset`] gives.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileInput {
    pub source: FileSource,
    /// None: the label it has, else one made from the file name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// None: as it is; empty: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<String>,
    /// The picture's own description. None: as it is; empty: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alt: Option<String>,
}

impl FileInput {
    pub fn path(path: impl Into<PathBuf>) -> Self {
        Self::of(FileSource::Path {
            path: path.into(),
            link: false,
        })
    }

    pub fn keep(sha256: Sha256) -> Self {
        Self::of(FileSource::Keep { sha256 })
    }

    pub fn of(source: FileSource) -> Self {
        Self {
            source,
            label: None,
            said: None,
            alt: None,
        }
    }

    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NewAsset {
    pub name: String,
    /// None: what its first file is.
    #[serde(default)]
    pub kind: Option<AssetKind>,
    pub files: Vec<FileInput>,
    #[serde(default)]
    pub called: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub loras: Vec<AssetLora>,
    #[serde(default)]
    pub made_by: Option<String>,
}

/// What one Save changes; what is None stays. However much it changes, it makes at most one version.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AssetEdit {
    pub name: Option<String>,
    pub kind: Option<AssetKind>,
    pub tags: Option<Vec<String>>,
    pub called: Option<String>,
    pub description: Option<String>,
    /// The whole new list, in its order.
    pub files: Option<Vec<FileInput>>,
    pub loras: Option<Vec<AssetLora>>,
    /// Picture descriptions by SHA-256, added to those there are; an empty one is removed.
    pub alt: Option<BTreeMap<String, String>>,
    /// Another version the asset already has becomes the current one ("Use version 2 again").
    pub current: Option<u32>,
    pub made_by: Option<String>,
}

/// Takes one change back, as long as the asset is still as that change left it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetUndo {
    pub id: AssetId,
    /// The revision the change made.
    pub rev: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetChange {
    /// The asset after the change.
    pub asset: Asset,
    /// None: nothing was different, nothing was written.
    pub undo: Option<AssetUndo>,
    /// Whether the change made a new version ("Saved as version 4").
    pub new_version: bool,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AssetSort {
    /// Last used first (never used: when it was made); with search words, the best match first.
    #[default]
    Used,
    Name,
    /// Newest first.
    Made,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AssetQuery {
    /// Words that must all be found in the name, tags, labels, description or "called".
    pub text: String,
    pub kind: Option<AssetKind>,
    pub tag: Option<String>,
    /// Only assets with a file of this kind (a file field's "From Assets…").
    pub holds: Option<FileKind>,
    pub sort: AssetSort,
    /// The page Deleted.
    pub deleted: bool,
    pub offset: usize,
    /// None: all.
    pub limit: Option<usize>,
}

/// An asset as a list shows it: its current version.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetSummary {
    pub id: AssetId,
    pub rev: u64,
    pub name: String,
    pub kind: AssetKind,
    pub tags: Vec<String>,
    pub made: String,
    pub changed: String,
    pub used: Option<String>,
    /// When it was deleted (the page Deleted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted: Option<String>,
    pub current: u32,
    pub versions: usize,
    pub called: String,
    pub description: String,
    pub files: Vec<AssetFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AssetLora>,
}

impl From<&Asset> for AssetSummary {
    fn from(a: &Asset) -> Self {
        let v = a.now().cloned().unwrap_or_default();
        Self {
            id: a.id.clone(),
            rev: a.rev,
            name: a.name.clone(),
            kind: a.kind,
            tags: a.tags.clone(),
            made: a.made.clone(),
            changed: a.changed.clone(),
            used: a.used.clone(),
            deleted: None,
            current: a.current,
            versions: a.versions.len(),
            called: v.called,
            description: v.description,
            files: v.files,
            loras: v.loras,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetList {
    pub assets: Vec<AssetSummary>,
    /// How many match, on every page together.
    pub total: usize,
    pub counts: AssetCounts,
    /// Item files that cannot be read. They are left as they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub damaged: Vec<DamagedAsset>,
}

/// How many there are in the whole library, whatever was searched for.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetCounts {
    pub all: usize,
    pub kinds: BTreeMap<AssetKind, usize>,
    pub tags: BTreeMap<String, usize>,
    pub deleted: usize,
    /// Bytes of every copy the library holds, all versions and the deleted ones included.
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DamagedAsset {
    /// The file in the assets folder (`items/as_….json`).
    pub file: String,
    pub message: String,
}

/// A name of the library with its labels, for the "@" list and for finding names in a text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetName {
    pub id: AssetId,
    pub name: String,
    pub labels: Vec<String>,
}

/// One file of a version on this computer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetFileState {
    pub label: String,
    pub sha256: Sha256,
    pub state: FileState,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FileState {
    Ready {
        path: PathBuf,
    },
    /// The copy, or the linked file, is not there any more.
    Gone {
        path: PathBuf,
    },
    /// A linked file has other content than when it was added ("changed outside Graft").
    Changed {
        path: PathBuf,
    },
}

/// A small picture of a file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetThumb {
    /// A PNG or JPEG of at most 512 px (a video: a still of it).
    Picture { path: PathBuf },
    /// The loudness of a sound over its length, 0 to 255, for a waveform in the colours of the window.
    Waveform { peaks: Vec<u8> },
    /// The first lines.
    Text { text: String },
    /// There is none for this kind of file, or it could not be made.
    None,
}

/// A workflow that uses an asset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetUse {
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The document, when it is open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
    /// The name the workflow knows it by.
    pub name: String,
    pub version: u32,
}

/// What a file of assets holds, read before anything of it is taken in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportPlan {
    pub assets: Vec<ImportItem>,
    /// Bytes the import would add.
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportItem {
    pub asset: AssetSummary,
    pub bytes: u64,
    /// The name it would get here: another one when the library has this name already.
    pub name: String,
    pub state: ImportState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImportState {
    New,
    /// Another asset has its name.
    NameTaken,
    /// The library has it and gets versions it does not have.
    NewVersions,
    /// The library has all of it.
    Same,
}

/// The user's choice for one asset of the file; those not named come in as the plan says.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportChoice {
    pub id: AssetId,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub skip: bool,
}

/// Why a call on the library was refused. Nothing was changed then.
#[derive(
    Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum AssetError {
    #[error("no asset {which} on this PC")]
    NotFound { which: String },
    #[error("{problem}")]
    BadName { name: String, problem: String },
    #[error("there is an asset called @{name} already; {free} is free")]
    NameTaken { name: String, free: String },
    #[error("two files are called {label}")]
    LabelTaken { label: String },
    /// Read it again and make the change on the new revision.
    #[error("@{name} was changed meanwhile")]
    Outdated { name: String, rev: u64 },
    #[error("{} more room is needed on the disk", crate::fs_util::size_label(*needed))]
    NoRoom { needed: u64 },
    #[error("{file} cannot be read: {message}. It was left as it is")]
    Damaged { file: String, message: String },
    #[error("{message}")]
    BadFile { path: PathBuf, message: String },
    #[error("the file is not usable: {message}")]
    BadBundle { message: String },
    #[error("{message}")]
    Io { message: String },
    #[error("{message}")]
    Refused { message: String },
}

/// One call on the library; [`AssetReply`] is its answer. Clients use the methods of `EngineApi::assets` instead.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "call", rename_all = "snake_case")]
pub enum AssetCall {
    List {
        query: AssetQuery,
    },
    Get {
        id: AssetId,
    },
    Find {
        name: String,
    },
    Names,
    FreeName {
        name: String,
    },
    Add {
        asset: Box<NewAsset>,
    },
    Edit {
        id: AssetId,
        rev: u64,
        edit: Box<AssetEdit>,
    },
    Tag {
        ids: Vec<AssetId>,
        add: Vec<String>,
        remove: Vec<String>,
    },
    Duplicate {
        id: AssetId,
    },
    Delete {
        ids: Vec<AssetId>,
    },
    Restore {
        ids: Vec<AssetId>,
    },
    RemoveVersions {
        id: AssetId,
        rev: u64,
        versions: Vec<u32>,
    },
    Undo {
        changes: Vec<AssetUndo>,
    },
    FindFile {
        id: AssetId,
        sha256: Sha256,
        path: PathBuf,
    },
    Files {
        id: AssetId,
        version: Option<u32>,
    },
    Thumb {
        id: AssetId,
        sha256: Sha256,
    },
    Used {
        ids: BTreeSet<AssetId>,
    },
    UsedBy {
        id: AssetId,
    },
    Export {
        ids: Vec<AssetId>,
        target: PathBuf,
        all_versions: bool,
    },
    ExportBytes {
        ids: Vec<AssetId>,
        all_versions: bool,
    },
    ImportPlan {
        file: PathBuf,
    },
    Import {
        file: PathBuf,
        choices: Vec<ImportChoice>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "reply", content = "value", rename_all = "snake_case")]
pub enum AssetReply {
    Done,
    List(AssetList),
    Asset(Option<Box<Asset>>),
    Names(Vec<AssetName>),
    Name(String),
    Change(Box<AssetChange>),
    Changes(Vec<AssetChange>),
    Files(Vec<AssetFileState>),
    Thumb(AssetThumb),
    Uses(Vec<AssetUse>),
    Bytes(u64),
    Plan(ImportPlan),
}
