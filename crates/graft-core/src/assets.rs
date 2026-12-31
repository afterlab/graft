//! The calls on the user's library of assets, the same for the app, the command line and agents:
//! `engine.assets().find("mira").await?` (contract: core-api.md, section Assets).

use crate::{CoreError, EngineApi, Result};
use graft_types::{
    Asset, AssetCall, AssetChange, AssetEdit, AssetFileState, AssetId, AssetList, AssetName,
    AssetQuery, AssetReply, AssetThumb, AssetUndo, AssetUse, ImportChoice, ImportPlan, NewAsset,
    Sha256,
};
use std::path::PathBuf;

/// `engine.assets()` on every engine.
pub trait AssetsExt: EngineApi {
    fn assets(&self) -> Assets<'_, Self> {
        Assets(self)
    }
}

impl<E: EngineApi + ?Sized> AssetsExt for E {}

pub struct Assets<'a, E: ?Sized>(&'a E);

/// The value of the reply a call has.
macro_rules! ask {
    ($self:ident, $call:expr, $reply:pat => $value:expr) => {
        match $self.0.asset_call($call).await? {
            $reply => Ok($value),
            other => Err(CoreError::Other {
                message: format!("unexpected answer of the asset library: {other:?}"),
            }),
        }
    };
}

impl<E: EngineApi + ?Sized> Assets<'_, E> {
    /// Search, one page of it, with the counts of the whole library.
    pub async fn list(&self, query: AssetQuery) -> Result<AssetList> {
        ask!(self, AssetCall::List { query }, AssetReply::List(l) => l)
    }

    /// Also a deleted one.
    pub async fn get(&self, id: AssetId) -> Result<Option<Asset>> {
        ask!(self, AssetCall::Get { id }, AssetReply::Asset(a) => a.map(|a| *a))
    }

    /// By name, in any case, with or without the @.
    pub async fn find(&self, name: &str) -> Result<Option<Asset>> {
        let name = name.to_owned();
        ask!(self, AssetCall::Find { name }, AssetReply::Asset(a) => a.map(|a| *a))
    }

    /// Every name with its labels (for `KnownNames` and the "@" list).
    pub async fn names(&self) -> Result<Vec<AssetName>> {
        ask!(self, AssetCall::Names, AssetReply::Names(n) => n)
    }

    /// `name`, or the next one that is free (`mira_2`).
    pub async fn free_name(&self, name: &str) -> Result<String> {
        let name = name.to_owned();
        ask!(self, AssetCall::FreeName { name }, AssetReply::Name(n) => n)
    }

    pub async fn add(&self, asset: NewAsset) -> Result<AssetChange> {
        let asset = Box::new(asset);
        ask!(self, AssetCall::Add { asset }, AssetReply::Change(c) => *c)
    }

    /// One Save. `rev` is the revision the user saw; `AssetError::Outdated` when there is a newer one.
    pub async fn edit(&self, id: AssetId, rev: u64, edit: AssetEdit) -> Result<AssetChange> {
        let edit = Box::new(edit);
        ask!(self, AssetCall::Edit { id, rev, edit }, AssetReply::Change(c) => *c)
    }

    /// Adds and removes tags of several assets; those that have them already are not changed.
    pub async fn tag(
        &self,
        ids: Vec<AssetId>,
        add: Vec<String>,
        remove: Vec<String>,
    ) -> Result<Vec<AssetChange>> {
        ask!(self, AssetCall::Tag { ids, add, remove }, AssetReply::Changes(c) => c)
    }

    pub async fn duplicate(&self, id: AssetId) -> Result<AssetChange> {
        ask!(self, AssetCall::Duplicate { id }, AssetReply::Change(c) => *c)
    }

    /// To the page Deleted, where they wait 30 days.
    pub async fn delete(&self, ids: Vec<AssetId>) -> Result<Vec<AssetChange>> {
        ask!(self, AssetCall::Delete { ids }, AssetReply::Changes(c) => c)
    }

    /// Back from Deleted; under another name when its own was given away meanwhile.
    pub async fn restore(&self, ids: Vec<AssetId>) -> Result<Vec<AssetChange>> {
        ask!(self, AssetCall::Restore { ids }, AssetReply::Changes(c) => c)
    }

    /// Never the current one. Ask first and name the workflows that use one ([`used_by`](Self::used_by)).
    pub async fn remove_versions(
        &self,
        id: AssetId,
        rev: u64,
        versions: Vec<u32>,
    ) -> Result<AssetChange> {
        ask!(self, AssetCall::RemoveVersions { id, rev, versions }, AssetReply::Change(c) => *c)
    }

    /// Takes changes back, the last one first; all or none (`AssetError::Outdated` when one was changed since).
    pub async fn undo(&self, changes: Vec<AssetUndo>) -> Result<Vec<AssetChange>> {
        ask!(self, AssetCall::Undo { changes }, AssetReply::Changes(c) => c)
    }

    /// "Find file…" of a linked file that is gone: `path` must have the same content.
    pub async fn find_file(
        &self,
        id: AssetId,
        sha256: Sha256,
        path: PathBuf,
    ) -> Result<AssetChange> {
        ask!(self, AssetCall::FindFile { id, sha256, path }, AssetReply::Change(c) => *c)
    }

    /// Where the files of a version are (None: the current one), and whether they are as they were.
    pub async fn files(&self, id: AssetId, version: Option<u32>) -> Result<Vec<AssetFileState>> {
        ask!(self, AssetCall::Files { id, version }, AssetReply::Files(f) => f)
    }

    /// Made when it is asked for the first time.
    pub async fn thumb(&self, id: AssetId, sha256: Sha256) -> Result<AssetThumb> {
        ask!(self, AssetCall::Thumb { id, sha256 }, AssetReply::Thumb(t) => t)
    }

    /// A run used them.
    pub async fn used(&self, ids: impl IntoIterator<Item = AssetId>) -> Result<()> {
        let ids = ids.into_iter().collect();
        ask!(self, AssetCall::Used { ids }, AssetReply::Done => ())
    }

    /// The workflows that use it: the open ones as they are now, and the saved ones of the workflows folder.
    pub async fn used_by(&self, id: AssetId) -> Result<Vec<AssetUse>> {
        ask!(self, AssetCall::UsedBy { id }, AssetReply::Uses(u) => u)
    }

    /// Writes `<name>.assets.zip`, linked files included. Returns its bytes.
    pub async fn export(
        &self,
        ids: Vec<AssetId>,
        target: PathBuf,
        all_versions: bool,
    ) -> Result<u64> {
        ask!(self, AssetCall::Export { ids, target, all_versions }, AssetReply::Bytes(b) => b)
    }

    /// The bytes an export would have, to show before.
    pub async fn export_bytes(&self, ids: Vec<AssetId>, all_versions: bool) -> Result<u64> {
        ask!(self, AssetCall::ExportBytes { ids, all_versions }, AssetReply::Bytes(b) => b)
    }

    /// What an `.assets.zip`, or a Character card (its folder or its `character.json`), holds.
    pub async fn import_plan(&self, file: PathBuf) -> Result<ImportPlan> {
        ask!(self, AssetCall::ImportPlan { file }, AssetReply::Plan(p) => p)
    }

    pub async fn import(
        &self,
        file: PathBuf,
        choices: Vec<ImportChoice>,
    ) -> Result<Vec<AssetChange>> {
        ask!(self, AssetCall::Import { file, choices }, AssetReply::Changes(c) => c)
    }
}
