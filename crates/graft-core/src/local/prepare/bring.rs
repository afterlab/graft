//! The copy of a model file of the user's into a model folder: in the list of downloads like everything else that
//! arrives, so that it is seen, paused and cancelled there and goes on after a restart. The user's yes was for one file:
//! another one in its place is not taken, however long the copy waited.

use super::job::{Kept, retry};
use crate::{
    EngineEvent, Preparation, PrepareFile, PrepareFileState, PrepareState, Result,
    local::LocalEngine,
    util::{lock, other, short_id},
};
use graft_graph::Origin;
use graft_registry::{
    download::free_bytes,
    import::{self, FileStamp, Import, ImportError},
};
use graft_types::Sha256;
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// Between two tellings of how far it is, and two looks at the free space.
const TELL_EVERY: Duration = Duration::from_millis(250);
const LOOK_EVERY: Duration = Duration::from_secs(2);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ImportPlan {
    /// Links followed, and how it looked when the user said yes.
    pub from: PathBuf,
    pub stamp: FileStamp,
    pub to: PathBuf,
    /// The old file goes once the new one is in place.
    pub moves: bool,
    /// Where the model is, once it is over: `to`, or the same content that was here already.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// How far a copy is.
struct Going {
    done: u64,
    began: Instant,
    told: Instant,
    looked: Instant,
}

impl LocalEngine {
    /// Starts the copy, after the user's yes. `name`: the model's name in the list of models, once it is there.
    pub(in crate::local) fn start_import(
        &self,
        plan: ImportPlan,
        name: String,
        origin: Origin,
    ) -> Result<Preparation> {
        let id = short_id('p');
        let title = name.rsplit('/').next().unwrap_or(&name).to_owned();
        let row = PrepareFile {
            plugin: "import".into(),
            model: name,
            title: title.clone(),
            bytes: plan.stamp.size,
            done_bytes: 0,
            state: PrepareFileState::Waiting,
            note: None,
            problem: None,
        };
        let kept = Kept {
            shown: Preparation {
                id: id.clone(),
                graph: String::new(),
                doc: None,
                title,
                state: PrepareState::Downloading,
                files: vec![row],
                python: None,
                done_bytes: 0,
                total_bytes: 0,
                bytes_per_sec: 0,
                seconds_left: None,
                ready: false,
                problems: Vec::new(),
                then_run: false,
                jobs: Vec::new(),
                origin,
                turn: None,
                card: None,
                ended_ms: None,
                stopping: false,
                removed_bytes: 0,
            },
            choices: Vec::new(),
            given: Vec::new(),
            envs: Vec::new(),
            source: None,
            links: Vec::new(),
            line: None,
            folder: None,
            import: Some(plan),
        };
        self.enlist(kept, Vec::new());
        self.change(&id, true, |_| {});
        self.go(&id);
        self.preparation(&id)
    }

    /// As the start does it after it was told.
    #[cfg(test)]
    pub(in crate::local) fn go_again(&self, id: &str) {
        self.go(id);
    }

    /// What became of it.
    pub(in crate::local) fn import_of(&self, id: &str) -> Option<ImportPlan> {
        let jobs = lock(&self.preparing.jobs);
        let job = jobs.iter().find(|j| j.kept.shown.id == id)?;
        job.kept.import.clone()
    }

    pub(super) async fn run_import(&self, id: &str, stop: &Arc<AtomicBool>, plan: ImportPlan) {
        let Some(me) = self.me.upgrade() else { return };
        self.on_file(id, 0, true, |f| {
            f.state = PrepareFileState::Downloading;
            f.note = Some("Copying the file".into());
            f.done_bytes = 0;
        });
        let (to, size) = (plan.to.clone(), plan.stamp.size);
        let work = {
            let (id, stop) = (id.to_owned(), stop.clone());
            tokio::task::spawn_blocking(move || me.copy_in(&id, &plan, &stop))
        };
        let end = (work.await)
            .unwrap_or_else(|e| Err(ImportError::Io(std::io::Error::other(e.to_string()))));
        let (place, note) = match end {
            Ok((place, hash, note)) => {
                if let Err(e) = self.rescan().await {
                    tracing::warn!("model scan after an import: {e}");
                }
                self.models.record_verified(&place, hash);
                self.hub.publish(EngineEvent::ModelsChanged);
                (place, note)
            }
            // Paused, cancelled, or Graft closes: whoever stopped it says so.
            Err(ImportError::Stopped) => return,
            Err(e) => {
                let why = super::super::import::why(&e, &to);
                self.change(id, true, |k| {
                    let p = &mut k.shown;
                    (p.state, p.bytes_per_sec) = (PrepareState::Failed, 0);
                    let f = &mut p.files[0];
                    (f.state, f.done_bytes, f.note) = (PrepareFileState::Failed, 0, None);
                    f.problem = Some(retry(why));
                });
                return;
            }
        };
        self.change(id, true, |k| {
            let p = &mut k.shown;
            (p.state, p.bytes_per_sec, p.stopping) = (PrepareState::Done, 0, false);
            p.problems = note.iter().cloned().collect();
            let f = &mut p.files[0];
            (f.state, f.done_bytes, f.note) = (PrepareFileState::Done, size, None);
            if let Some(i) = &mut k.import {
                (i.done, i.note) = (Some(place), note);
            }
        });
    }

    /// The copy itself: where the model is now, its hash, and what is to be said.
    fn copy_in(
        &self,
        id: &str,
        plan: &ImportPlan,
        stop: &AtomicBool,
    ) -> std::result::Result<(PathBuf, Sha256, Option<String>), ImportError> {
        let dir = plan.to.parent().unwrap_or(&plan.to);
        std::fs::create_dir_all(dir)?;
        let keep = self.room_in(dir.to_path_buf()).keep_free;
        let now = Instant::now();
        let going = Mutex::new(Going {
            done: 0,
            began: now,
            told: now,
            looked: now,
        });
        let full = AtomicBool::new(false);
        let go = |bytes: u64| {
            #[cfg(test)]
            while self.preparing.hold_imports.load(Ordering::Relaxed)
                && !stop.load(Ordering::Relaxed)
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut g = lock(&going);
            g.done += bytes;
            // Other programs fill the disk too.
            if g.looked.elapsed() >= LOOK_EVERY {
                g.looked = Instant::now();
                full.store(free_bytes(dir).is_some_and(|f| f < keep), Ordering::Relaxed);
            }
            if g.told.elapsed() >= TELL_EVERY {
                g.told = Instant::now();
                let rate = (g.done as f64 / g.began.elapsed().as_secs_f64()) as u64;
                self.tell_import(id, g.done, rate);
            }
            !stop.load(Ordering::Relaxed) && !full.load(Ordering::Relaxed)
        };
        let one = Import {
            from: &plan.from,
            stamp: &plan.stamp,
            part: &import::part_path(&plan.to, id),
            to: &plan.to,
            check: plan.moves,
        };
        let here = |hash: &Sha256| self.here_already(plan.stamp.size, hash);
        let hash = match one.copy(&|h| here(h).is_some(), &go) {
            Ok(hash) => hash,
            Err(ImportError::Same(hash)) => {
                let same = here(&hash).ok_or(ImportError::Changed)?;
                return Ok((same.path, hash, None));
            }
            Err(ImportError::Stopped) if full.load(Ordering::Relaxed) => {
                return Err(ImportError::DiskFull);
            }
            Err(e) => return Err(e),
        };
        // Stopped at the very end: the new file is ours to take back, and the old one is still there.
        if stop.load(Ordering::Relaxed) {
            graft_types::fs_util::remove_file(&plan.to)?;
            return Err(ImportError::Stopped);
        }
        let stays = plan
            .moves
            .then(|| import::remove_source(&plan.from, &plan.stamp).err())
            .flatten();
        let note = stays.map(|e| {
            let why = match e {
                ImportError::Io(e) => format!(" ({e})"),
                _ => String::new(),
            };
            format!(
                "The model is here, but the old file could not be removed{why}: it is there still."
            )
        });
        Ok((plan.to.clone(), hash, note))
    }

    fn tell_import(&self, id: &str, done: u64, rate: u64) {
        self.change(id, false, |k| {
            // The last words of one that was stopped.
            if k.shown.state != PrepareState::Downloading {
                return;
            }
            k.shown.bytes_per_sec = rate;
            let f = &mut k.shown.files[0];
            f.done_bytes = done.min(f.bytes);
            if done > f.bytes {
                f.note = Some("Checking the file".into());
            }
        });
    }

    /// A model file with this content, if there is one. Files of that size whose content is not known yet are read.
    pub(in crate::local) fn here_already(
        &self,
        size: u64,
        hash: &Sha256,
    ) -> Option<crate::ModelEntry> {
        let all = self.models.list(&Default::default());
        let mut all = all.into_iter().filter(|e| !e.is_folder() && e.size == size);
        all.find(|e| match &e.sha256 {
            Some(known) => known == hash,
            None => self.models.hash_now(&e.path).is_ok_and(|h| h == *hash),
        })
    }

    /// Waits for a short one. `None`: it goes on, or somebody paused it.
    pub(in crate::local) async fn import_ended(
        &self,
        id: &str,
        events: &crate::EventStream,
        wait: Duration,
    ) -> Result<Option<ImportPlan>> {
        let Ok(p) = tokio::time::timeout(wait, self.download_ended(id, events)).await else {
            return Ok(None);
        };
        let p = p?;
        match p.state {
            PrepareState::Done => Ok(self.import_of(id)),
            PrepareState::Failed => {
                let why = p.files.into_iter().find_map(|f| f.problem);
                Err(other(why.map_or_else(String::new, |w| w.message)))
            }
            PrepareState::Cancelled => Err(crate::CoreError::Denied {
                reason: "the user cancelled the import".into(),
            }),
            _ => Ok(None),
        }
    }
}
