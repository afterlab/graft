//! The one way model files get onto this PC. Whoever wants a file (a workflow being set up, a click in the window, the
//! assistant, an agent, the command line) shares one download of it: it is told to all of them, and it stops only when
//! nobody wants it any more. What arrived is kept for the next time.

use super::LocalEngine;
use crate::{
    EngineEvent, download as installer,
    prepare::DownloadRoom,
    sources::{Auth, NetworkSettings, ResolvedModel, network::DEFAULT_HF_ENDPOINT},
    util::lock,
};
use graft_registry::{
    DeclaredEntry,
    download::{
        self, DISK_MARGIN, DownloadError, DownloadProgress, DownloadState, ErrorKind, free_bytes,
    },
};
use graft_types::Sha256;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Semaphore, watch};

/// Files that are fetched at the same time; the next ones wait.
const AT_ONCE: usize = 3;
/// How often the free space is looked at while a file arrives.
const LOOK_EVERY: Duration = Duration::from_secs(2);
/// On a disk of its own the download folder is as good as full below this (the queue's rule for the outputs folder).
const OTHER_DISK: u64 = 1_000_000_000;

/// One download: a model a pack declares (a file or a folder), or one file of a link.
#[derive(Clone)]
pub(super) enum Unit {
    Declared(Box<DeclaredEntry>),
    /// With its one file.
    Link(Box<ResolvedModel>),
}

impl Unit {
    /// Where it goes under the download folder: two that go to one place are one download.
    pub fn place(&self) -> String {
        match self {
            Self::Declared(d) => d.name.clone(),
            Self::Link(m) => m.files.first().map(|f| f.relative()).unwrap_or_default(),
        }
    }

    /// Bytes that are here of it, whole or not.
    pub fn here(&self, dir: &Path) -> u64 {
        match self {
            Self::Declared(d) => {
                let plan = download::plan_missing(d, dir);
                plan.total_bytes - plan.download_bytes
            }
            Self::Link(m) => (m.files.iter())
                .map(|f| match installer::in_place(f, dir) {
                    true => f.size,
                    false => installer::partial_bytes(f, dir),
                })
                .sum(),
        }
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Declared(d) => d.model.total_bytes(),
            Self::Link(m) => m.total_bytes(),
        }
    }

    /// Bytes an unfinished download of it left.
    pub fn left_over(&self, dir: &Path) -> u64 {
        match self {
            Self::Declared(d) => download::left_over(d, dir),
            Self::Link(m) => (m.files.iter())
                .map(|f| installer::partial_bytes(f, dir))
                .sum(),
        }
    }

    /// Throws away what an unfinished download of it left.
    pub fn discard(&self, dir: &Path) -> std::io::Result<()> {
        match self {
            Self::Declared(d) => download::discard(d, dir),
            Self::Link(m) => m.files.iter().try_for_each(|f| installer::discard(f, dir)),
        }
    }
}

/// A file that arrived and was checked.
#[derive(Clone)]
struct Arrived {
    path: PathBuf,
    sha256: Sha256,
}

type End = Option<Result<(), DownloadError>>;

struct Transfer {
    stop: Arc<AtomicBool>,
    /// Who wants it: each one's word that it does not any more. Changed only under the lock of [`Transfers::running`].
    wanted: Mutex<Vec<Arc<AtomicBool>>>,
    progress: watch::Receiver<Option<DownloadProgress>>,
    end: watch::Receiver<End>,
}

pub(crate) struct Transfers {
    /// By [`Unit::place`].
    running: Mutex<HashMap<String, Arc<Transfer>>>,
    turns: Arc<Semaphore>,
}

impl Default for Transfers {
    fn default() -> Self {
        Self {
            running: Mutex::default(),
            turns: Arc::new(Semaphore::new(AT_ONCE)),
        }
    }
}

impl Transfers {
    pub fn runs(&self, place: &str) -> bool {
        lock(&self.running).contains_key(place)
    }

    /// Stops one for everybody. False when none runs.
    pub fn stop(&self, place: &str) -> bool {
        let running = lock(&self.running);
        let found = running.get(place);
        found.inspect(|t| t.stop.store(true, Ordering::Relaxed));
        found.is_some()
    }

    /// Joins the one that runs already.
    fn join(&self, place: &str, stop: &Arc<AtomicBool>) -> Option<Arc<Transfer>> {
        let running = lock(&self.running);
        let t = running.get(place)?;
        if t.stop.load(Ordering::Relaxed) {
            return None;
        }
        lock(&t.wanted).push(stop.clone());
        Some(t.clone())
    }

    /// Waits for a download that nobody wants any more to let go of its file.
    pub async fn settle(&self, place: &str) {
        loop {
            let t = lock(&self.running).get(place).cloned();
            let Some(t) = t.filter(|t| t.stop.load(Ordering::Relaxed)) else {
                return;
            };
            let _ = ended(&t).await;
        }
    }

    /// Somebody does not want its files any more: downloads that nobody else wants stop now.
    pub fn review(&self) {
        for t in lock(&self.running).values() {
            if lock(&t.wanted).iter().all(|w| w.load(Ordering::Relaxed)) {
                t.stop.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Whether every download that runs was told to stop.
    #[cfg(test)]
    pub fn stopping(&self) -> bool {
        let running = lock(&self.running);
        running.values().all(|t| t.stop.load(Ordering::Relaxed))
    }

    /// One less wants it. Whether it was the last.
    fn leave(&self, t: &Transfer, stop: &Arc<AtomicBool>) -> bool {
        let _running = lock(&self.running);
        let mut wanted = lock(&t.wanted);
        wanted.retain(|w| !Arc::ptr_eq(w, stop));
        let last = wanted.iter().all(|w| w.load(Ordering::Relaxed));
        if last {
            t.stop.store(true, Ordering::Relaxed);
        }
        last
    }
}

fn stopped_error() -> DownloadError {
    DownloadError::new(
        ErrorKind::Cancelled,
        "the download was cancelled; what arrived is kept and resumes next time",
    )
}

/// Returns once `stop` is set.
pub(super) async fn until_stopped(stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn ended(t: &Transfer) -> Result<(), DownloadError> {
    let mut end = t.end.clone();
    let found = end.wait_for(Option::is_some).await;
    let found = found.ok().and_then(|e| e.clone());
    found.unwrap_or_else(|| {
        Err(DownloadError::new(
            ErrorKind::Other,
            "the download stopped by itself",
        ))
    })
}

/// No byte came for this long: whoever watches is told that Graft waits, not the speed of before.
const QUIET: Duration = Duration::from_millis(if cfg!(test) { 300 } else { 5000 });

/// What is said of a download nothing arrives for, unless it says something itself.
fn silent(p: &DownloadProgress) -> Option<DownloadProgress> {
    let going = p.state == DownloadState::Downloading && p.message.is_none() && p.bytes_per_sec > 0;
    going.then(|| DownloadProgress {
        bytes_per_sec: 0,
        message: Some("waiting for the connection".into()),
        ..p.clone()
    })
}

impl LocalEngine {
    /// Fetches `unit`, or joins the download of it that runs already, and lists it once it is here. `stop`: this caller
    /// does not want it any more; the download goes on when somebody else does. `tell` hears how far it is.
    pub(super) async fn fetch(
        &self,
        unit: &Unit,
        auth: Auth,
        stop: &Arc<AtomicBool>,
        tell: impl Fn(&DownloadProgress),
    ) -> Result<(), DownloadError> {
        let place = unit.place();
        let transfer = loop {
            if stop.load(Ordering::Relaxed) {
                return Err(stopped_error());
            }
            if let Some(t) = self.transfers.join(&place, stop) {
                break t;
            }
            // One that was stopped lets go of its file first.
            let ending = lock(&self.transfers.running).get(&place).cloned();
            if let Some(t) = ending {
                let _ = ended(&t).await;
                continue;
            }
            let turns = self.transfers.turns.clone();
            let turn = tokio::select! {
                turn = turns.acquire_owned() => turn.map_err(|_| stopped_error())?,
                () = until_stopped(stop) => return Err(stopped_error()),
            };
            if let Some(t) = self.begin(unit, &place, auth.clone(), stop, turn) {
                break t;
            }
        };
        let mut progress = transfer.progress.clone();
        // What was told before this caller came.
        progress.mark_changed();
        let end = ended(&transfer);
        tokio::pin!(end);
        let mut quiet = false;
        loop {
            tokio::select! {
                result = &mut end => {
                    self.transfers.leave(&transfer, stop);
                    return result;
                }
                Ok(()) = progress.changed() => {
                    let now = progress.borrow_and_update().clone();
                    now.iter().for_each(&tell);
                    quiet = false;
                }
                // The downloader itself waits much longer before it asks again.
                () = tokio::time::sleep(QUIET), if !quiet => {
                    quiet = true;
                    let now = progress.borrow().clone();
                    now.as_ref().and_then(silent).iter().for_each(&tell);
                }
                () = until_stopped(stop) => {
                    if self.transfers.leave(&transfer, stop) {
                        let _ = (&mut end).await;
                    }
                    return Err(stopped_error());
                }
            }
        }
    }

    /// Starts a download; `None` when somebody else did a moment ago.
    fn begin(
        &self,
        unit: &Unit,
        place: &str,
        auth: Auth,
        wanted: &Arc<AtomicBool>,
        turn: tokio::sync::OwnedSemaphorePermit,
    ) -> Option<Arc<Transfer>> {
        let mut running = lock(&self.transfers.running);
        if running.contains_key(place) {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (say, progress) = watch::channel(None);
        let (finish, end) = watch::channel(None);
        let transfer = Arc::new(Transfer {
            stop: stop.clone(),
            wanted: Mutex::new(vec![wanted.clone()]),
            progress,
            end,
        });
        running.insert(place.to_owned(), transfer.clone());
        drop(running);
        let (me, hub) = (self.me.clone(), self.hub.clone());
        let (dir, net) = (self.download_folder(), self.network());
        let keep = self.download_room().keep_free;
        let (unit, place) = (unit.clone(), place.to_owned());
        self.handle.spawn(async move {
            let _turn = turn;
            let models = me.upgrade().map(|e| e.models.clone());
            let work = tokio::task::spawn_blocking(move || {
                let publish = matches!(unit, Unit::Declared(_));
                let looked = Mutex::new(Instant::now());
                let full = AtomicBool::new(false);
                let on = |p: DownloadProgress| {
                    // Other programs fill the disk too: the reserve holds while the file arrives.
                    let due = {
                        let mut looked = lock(&looked);
                        let due = looked.elapsed() >= LOOK_EVERY;
                        if due {
                            *looked = Instant::now();
                        }
                        due
                    };
                    if due && free_bytes(&dir).is_some_and(|free| free < keep) {
                        full.store(true, Ordering::Relaxed);
                        stop.store(true, Ordering::Relaxed);
                    }
                    say.send_replace(Some(p.clone()));
                    if publish {
                        hub.publish(EngineEvent::ModelDownload { progress: p });
                    }
                };
                let arrived = get(&unit, &dir, &auth, &net, &stop, &on);
                match arrived {
                    Err(e) if full.load(Ordering::Relaxed) => {
                        Err(DownloadError::new(ErrorKind::DiskFull, e.message))
                    }
                    Err(e) => Err(e),
                    Ok(file) => {
                        // Every file was checked against its sha256: the content hash is known.
                        if let Some(models) = models {
                            if let Err(e) = models.scan() {
                                tracing::warn!("model scan after the download: {e}");
                            }
                            models.record_verified(&file.path, file.sha256);
                        }
                        Ok(())
                    }
                }
            });
            let result = work.await.unwrap_or_else(|e| {
                let message = format!("the download task failed: {e}");
                Err(DownloadError::new(ErrorKind::Other, message))
            });
            if let Some(engine) = me.upgrade() {
                lock(&engine.transfers.running).remove(&place);
            }
            finish.send_replace(Some(result));
        });
        Some(transfer)
    }

    /// Whether `bytes` more can be downloaded, and what Graft leaves free. Asks the disk each time.
    pub fn download_room(&self) -> DownloadRoom {
        self.room_in(self.download_folder())
    }

    /// The same for any folder models are brought into.
    pub(super) fn room_in(&self, folder: PathBuf) -> DownloadRoom {
        let keep = self.storage_limits().keep_free;
        let keep_free = match () {
            // A command stops only when the disk is as good as full (as its queue does).
            () if self.headless => DISK_MARGIN,
            () if download::same_drive(&folder, &self.config.data_dir) => keep.max(DISK_MARGIN),
            () => keep.clamp(DISK_MARGIN, OTHER_DISK),
        };
        DownloadRoom {
            free: free_bytes(&folder),
            keep_free,
            promised: self.promised_in(&folder, &[]),
            folder,
        }
    }
}

fn get(
    unit: &Unit,
    dir: &Path,
    auth: &Auth,
    net: &NetworkSettings,
    stop: &AtomicBool,
    on: &(dyn Fn(DownloadProgress) + Sync),
) -> Result<Arrived, DownloadError> {
    match unit {
        Unit::Declared(d) => {
            let entry = mirrored(d, &net.hf_endpoint());
            let path = download::download(&entry, dir, auth.hf_token.as_deref(), stop, on)?;
            Ok(Arrived {
                path,
                sha256: d.digest.clone(),
            })
        }
        Unit::Link(m) => {
            let files = installer::install(m, dir, auth, net, stop, on)?;
            let file = files.into_iter().next();
            let file = file.ok_or_else(|| DownloadError::new(ErrorKind::Other, "no file came"))?;
            Ok(Arrived {
                path: file.path,
                sha256: Sha256::new(&file.sha256),
            })
        }
    }
}

/// The same files from the Hugging Face mirror of Preferences > Network; hashes and names stay.
fn mirrored(d: &DeclaredEntry, endpoint: &str) -> DeclaredEntry {
    let mut d = d.clone();
    if endpoint != DEFAULT_HF_ENDPOINT {
        let urls: Vec<Option<String>> = (d.model.files.iter())
            .map(|f| {
                let url = d.model.url_of(f)?;
                let rest = url.strip_prefix(DEFAULT_HF_ENDPOINT)?;
                Some(format!("{endpoint}{rest}"))
            })
            .collect();
        for (f, url) in d.model.files.iter_mut().zip(urls) {
            f.url = url.or_else(|| f.url.take());
        }
    }
    d
}
