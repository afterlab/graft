//! The library of assets in the engine: calls run where they may wait for the disk, changes are told to every client.

use super::LocalEngine;
use crate::{EngineEvent, Result, util::other};
use graft_types::{AssetCall, AssetId, AssetReply};
use std::collections::BTreeSet;

impl LocalEngine {
    /// The library itself, for drawing without waiting.
    pub fn asset_library(&self) -> &graft_assets::MemoryLibrary {
        &self.assets
    }

    pub(super) async fn call_assets(&self, call: AssetCall) -> Result<AssetReply> {
        let library = self.assets.clone();
        let reply = tokio::task::spawn_blocking(move || library.call(call))
            .await
            .map_err(|e| other(e.to_string()))??;
        let ids: BTreeSet<AssetId> = match &reply {
            AssetReply::Change(c) if c.undo.is_some() => [c.asset.id.clone()].into(),
            AssetReply::Changes(all) => all.iter().map(|c| c.asset.id.clone()).collect(),
            _ => BTreeSet::new(),
        };
        if !ids.is_empty() {
            self.hub.publish(EngineEvent::AssetsChanged {
                ids: ids.into_iter().collect(),
            });
        }
        Ok(reply)
    }
}

#[cfg(test)]
#[path = "assets_tests.rs"]
mod tests;
