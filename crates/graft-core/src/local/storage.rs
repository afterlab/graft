//! What Graft holds on the disk (Preferences, `graft storage`): the session's temporary files and the disk cache,
//! their limits, and why the queue waits when the disk is short of space. The rules are `graft_engine::storage`.

use super::LocalEngine;
use crate::{EngineEvent, JobSnapshot, StoragePart, util::lock};
use graft_engine::{
    JobId, OpenDocuments, QueuePause, StorageChange, StorageCleared, StorageLimits, StorageState,
};
use std::path::{Path, PathBuf};
use tokio::sync::broadcast::error::RecvError;

/// The paths under `folder` that some JSON names.
fn paths_in(json: &serde_json::Value, folder: &Path, out: &mut Vec<PathBuf>) {
    match json {
        serde_json::Value::String(s) => {
            let path = Path::new(s);
            if path.starts_with(folder) {
                out.push(path.to_path_buf());
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| paths_in(v, folder, out)),
        serde_json::Value::Object(map) => map.values().for_each(|v| paths_in(v, folder, out)),
        _ => {}
    }
}

impl LocalEngine {
    /// The sizes, measured now, the limits, the free space and whether the queue waits for it.
    /// `EngineEvent::Storage` brings the same after every job and change.
    pub async fn storage_state(&self) -> StorageState {
        self.runtime.storage().await
    }

    pub fn storage_limits(&self) -> StorageLimits {
        self.runtime.storage_limits()
    }

    /// New limits, which hold at once (`[storage]` and `[cache] disk_gb` of the config file are for the next start).
    /// They are set by the call; what is over them goes while the answer is awaited.
    pub fn set_storage_limits(
        &self,
        limits: StorageLimits,
    ) -> impl Future<Output = StorageState> + Send + use<> {
        self.asset_library().set_keep_free(limits.keep_free);
        self.runtime.set_storage_limits(limits)
    }

    /// Deletes the temporary files nothing uses, or empties the disk cache.
    pub async fn clear_storage_part(&self, part: StoragePart) -> StorageCleared {
        match part {
            StoragePart::Temp => self.runtime.clear_temp().await,
            StoragePart::Cache => self.runtime.clear_disk_cache().await,
        }
    }

    /// Why the queue starts no job now (`Paused: disk space …`).
    pub fn queue_pause(&self) -> Option<QueuePause> {
        self.runtime.queue_pause()
    }

    /// Pauses the queue: the run that goes ends, no other starts. `agent`: an agent asks for it, not the person.
    pub fn pause_queue(&self, agent: bool) -> QueuePause {
        self.runtime.pause_queue(agent)
    }

    /// Ends the pause somebody made and looks at the disk again; gives the reason when the queue still waits.
    pub async fn resume_queue(&self) -> Option<QueuePause> {
        self.runtime.resume_queue().await
    }

    /// Ends the pause for a fault that was put right; one somebody made stays.
    pub async fn resume_fault(&self) -> Option<QueuePause> {
        match self.queue_pause() {
            Some(pause) if pause.reason != graft_engine::PauseReason::Fault => Some(pause),
            _ => self.resume_queue().await,
        }
    }

    /// `owner` (a viewer, a tab) shows these files: they stay until it names others.
    pub fn hold_files(&self, owner: &str, files: &[PathBuf]) {
        self.runtime.hold_files(owner, files);
    }

    /// A job as it is now, for the app's own views. `EngineApi::job_status` also keeps the previews of a finished job
    /// for a few minutes, because a client may read them next.
    pub fn job_snapshot(&self, job: &JobId) -> Option<JobSnapshot> {
        self.runtime.snapshot(job)
    }

    /// Temporary files of this session that some values name.
    pub(crate) fn temporary_files(&self, values: &[&serde_json::Value]) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for v in values {
            paths_in(v, &self.runtime.config.temp_dir, &mut out);
        }
        out
    }

    fn open_documents(&self) -> OpenDocuments {
        let graphs: Vec<_> = {
            let table = lock(&self.docs);
            let of = |(id, e): (&crate::DocId, &super::docs::DocEntry)| {
                (id.0.clone(), e.session.snapshot())
            };
            table.docs.iter().map(of).collect()
        };
        let mut open = OpenDocuments::default();
        for (id, graph) in graphs {
            open.docs.insert(id);
            if let Ok(json) = serde_json::to_value(&*graph) {
                open.files.extend(self.temporary_files(&[&json]));
            }
        }
        open
    }

    /// Storage pictures become `EngineEvent::Storage`, and the runtime learns which documents are open.
    pub(super) fn spawn_storage_forwarder(&self) {
        let me = self.me.clone();
        self.runtime.set_open_documents(move || {
            me.upgrade()
                .map(|engine| engine.open_documents())
                .unwrap_or_default()
        });
        let (mut rx, hub) = (self.runtime.subscribe_storage(), self.hub.clone());
        self.handle.spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(StorageChange { state, removed }) => {
                        hub.publish(EngineEvent::Storage { state, removed });
                    }
                    Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => break,
                }
            }
        });
    }
}
