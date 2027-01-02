//! Updates of an installed Graft. Velopack's update manager reads the releases of the GitHub repository
//! (pre-releases too while this version is one), downloads a newer version in the background and the status
//! bar says quietly that it is ready. Nothing is applied while work goes: Restart to Update waits for the
//! queue (and a Python setup) to finish, then the app quits as Quit does (unsaved work asks first), the engine
//! stops the Python workers, and the updater replaces the program and starts it again. The data folder
//! (Python environments, models, plugins, settings) lives outside the install and is never touched; what the user
//! put into the program's folder moves out of it first ([`graft_core::program_folder`]).
//!
//! A copy Velopack did not install (built from source, a development build) has no updates: Help > Check for
//! Updates says they come with the installed app.

#[cfg(target_os = "linux")]
mod restart;
mod shell;
#[cfg(test)]
mod tests;

use gpui_kit::*;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;
use velopack::{UpdateCheck, UpdateManager, VelopackAsset, sources::GithubSource};

/// The repository whose releases carry the update feed.
const REPOSITORY: &str = "https://github.com/afterlab/graft";

/// The first quiet check waits for start-up work; a long session checks again now and then.
const FIRST_CHECK: Duration = graft_tokens::timing::UPDATE_FIRST_CHECK;
const RECHECK: Duration = graft_tokens::timing::UPDATE_RECHECK;

/// What Check for Updates says in a copy without updates.
const UNAVAILABLE: &str =
    "Updates come with the installed app (Setup.exe on Windows, the AppImage on Linux).";

/// The update the updater applies once the app has quit and its workers have stopped ([`apply_on_exit`]), and
/// the file it is noted in.
static ARMED: Mutex<Option<(UpdateManager, VelopackAsset, PathBuf)>> = Mutex::new(None);

/// Beside the window's own files: the version an update was started for, until the next start has looked at it.
const RECORD: &str = "update-pending";

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Phase {
    /// Not an installed copy: no updates.
    Unavailable,
    Idle,
    Checking,
    UpToDate,
    Downloading {
        version: String,
        percent: i16,
    },
    /// Downloaded; applied by Restart to Update.
    Ready {
        version: String,
    },
    Failed(String),
}

/// Restart to Update, once chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum Restart {
    #[default]
    No,
    /// Runs were going: the restart happens when the queue is empty.
    WhenIdle,
    /// The app is quitting for it (the unsaved-changes question may still cancel).
    OnQuit,
}

/// A line for the canvas notice (only for a check the user asked for).
pub(crate) enum UpdateNotice {
    Said(SharedString),
    /// The check did not work: what happened, and what helps.
    Failed(crate::plain::Trouble),
    /// Check for Updates, with this version downloaded already.
    Ready(String),
}

pub(crate) struct Updates {
    manager: Option<UpdateManager>,
    phase: Phase,
    asset: Option<VelopackAsset>,
    /// The check under way was asked for (Help > Check for Updates): its outcome is said.
    asked: bool,
    /// With an update ready, Graft goes on looking for a newer one: a check is under way, and the version it
    /// is downloading.
    looking: bool,
    coming: Option<String>,
    record: PathBuf,
    /// The version the last update was for, when this start is not of it.
    failed: Option<String>,
    pub(crate) restart: Restart,
}

enum Msg {
    UpToDate,
    Found(String),
    Progress(i16),
    Ready(Box<VelopackAsset>),
    Failed(String),
}

impl EventEmitter<UpdateNotice> for Updates {}

impl Updates {
    /// `data`: where the window keeps its own files.
    pub(crate) fn new(data: &Path, cx: &mut Context<Self>) -> Self {
        Self::with(installed_manager(), data, cx)
    }

    fn with(manager: Option<UpdateManager>, data: &Path, cx: &mut Context<Self>) -> Self {
        let record = data.join(RECORD);
        let mut this = Self {
            manager,
            phase: Phase::Unavailable,
            asset: None,
            asked: false,
            looking: false,
            coming: None,
            failed: failed_update(&record, env!("CARGO_PKG_VERSION")),
            record,
            restart: Restart::No,
        };
        let Some(manager) = &this.manager else {
            return this;
        };
        this.phase = Phase::Idle;
        // An update downloaded in an earlier session waits for Restart to Update like a new one.
        if let Some(asset) = manager.get_update_pending_restart() {
            this.phase = Phase::Ready {
                version: asset.Version.clone(),
            };
            this.asset = Some(asset);
        }
        cx.spawn(async move |this, cx| {
            let mut wait = FIRST_CHECK;
            loop {
                cx.background_executor().timer(wait).await;
                if this.update(cx, |u, cx| u.check(false, cx)).is_err() {
                    break;
                }
                wait = RECHECK;
            }
        })
        .detach();
        this
    }

    /// The version an update was for that did not go through, once.
    pub(crate) fn take_failed(&mut self) -> Option<String> {
        self.failed.take()
    }

    pub(crate) fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Look for a newer release and download it; `asked` says the outcome on the canvas.
    pub(crate) fn check(&mut self, asked: bool, cx: &mut Context<Self>) {
        // Preferences > Network can turn the background check off (or work offline).
        if !asked && !graft_core::sources::NetworkSettings::load().updates_allowed() {
            return;
        }
        let Some(manager) = self.manager.clone() else {
            if asked {
                let why = graft_core::program_folder::updates_off().unwrap_or(UNAVAILABLE);
                cx.emit(UpdateNotice::Said(why.into()));
            }
            return;
        };
        let waiting = matches!(self.phase, Phase::Ready { .. });
        match &self.phase {
            Phase::Ready { .. } if self.looking => {
                self.asked |= asked;
                if let Some(version) = self.coming.as_ref().filter(|_| asked) {
                    cx.emit(UpdateNotice::Said(
                        format!("Downloading Graft {version}…").into(),
                    ));
                }
                return;
            }
            Phase::Checking => {
                self.asked |= asked;
                return;
            }
            Phase::Downloading { version, percent } => {
                if asked {
                    self.asked = true;
                    cx.emit(UpdateNotice::Said(
                        format!("Downloading Graft {version}: {percent}%").into(),
                    ));
                }
                return;
            }
            _ => {}
        }
        self.asked = asked;
        // The one that waits stays on offer while a newer one is looked for.
        let have = match &self.phase {
            Phase::Ready { version } => Some(version.clone()),
            _ => None,
        };
        match waiting {
            true => self.looking = true,
            false => self.phase = Phase::Checking,
        }
        cx.notify();
        let (tx, rx) = async_channel::unbounded();
        let spawned = std::thread::Builder::new()
            .name("graft-update".into())
            .spawn(move || fetch(&manager, have.as_deref(), &tx));
        if let Err(e) = spawned {
            self.receive(Msg::Failed(e.to_string()), cx);
            return;
        }
        cx.spawn(async move |this, cx| {
            while let Ok(msg) = rx.recv().await {
                if this.update(cx, |u, cx| u.receive(msg, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    fn receive(&mut self, msg: Msg, cx: &mut Context<Self>) {
        if let Phase::Ready { version } = &self.phase
            && !matches!(msg, Msg::Ready(_))
        {
            let version = version.clone();
            return self.receive_while_ready(msg, version, cx);
        }
        let said = match msg {
            Msg::UpToDate => {
                self.phase = Phase::UpToDate;
                Some(format!(
                    "Graft {} is up to date.",
                    env!("CARGO_PKG_VERSION")
                ))
            }
            Msg::Found(version) => {
                let said = format!("Downloading Graft {version}…");
                self.phase = Phase::Downloading {
                    version,
                    percent: 0,
                };
                Some(said)
            }
            Msg::Progress(p) => {
                if let Phase::Downloading { percent, .. } = &mut self.phase {
                    *percent = p;
                }
                None
            }
            Msg::Ready(asset) => {
                let version = asset.Version.clone();
                self.phase = Phase::Ready {
                    version: version.clone(),
                };
                self.asset = Some(*asset);
                (self.looking, self.coming) = (false, None);
                Some(format!(
                    "Graft {version} is ready: Restart to Update in the status bar."
                ))
            }
            Msg::Failed(e) => {
                tracing::warn!(target: "graft", "update check failed: {e}");
                if self.asked {
                    cx.emit(UpdateNotice::Failed(crate::plain::trouble(&e)));
                }
                self.phase = Phase::Failed(e);
                None
            }
        };
        if let Some(said) = said.filter(|_| self.asked) {
            cx.emit(UpdateNotice::Said(said.into()));
        }
        cx.notify();
    }

    /// A check with `ready` downloaded already: only a newer one that has arrived takes its place.
    fn receive_while_ready(&mut self, msg: Msg, ready: String, cx: &mut Context<Self>) {
        match msg {
            Msg::Found(version) => {
                if self.asked {
                    let said = format!("Downloading Graft {version}…");
                    cx.emit(UpdateNotice::Said(said.into()));
                }
                self.coming = Some(version);
            }
            Msg::UpToDate | Msg::Failed(_) => {
                if let Msg::Failed(e) = msg {
                    tracing::warn!(target: "graft", "update check failed: {e}");
                }
                (self.looking, self.coming) = (false, None);
                if self.asked {
                    cx.emit(UpdateNotice::Ready(ready));
                }
            }
            Msg::Progress(_) | Msg::Ready(_) => {}
        }
        cx.notify();
    }

    /// Quit is under way: the ready update goes to the updater when Restart to Update asked for it.
    pub(crate) fn on_quit(&mut self) {
        if self.restart != Restart::OnQuit {
            return;
        }
        if let (Some(manager), Some(asset)) = (&self.manager, &self.asset)
            && let Ok(mut armed) = ARMED.lock()
        {
            *armed = Some((manager.clone(), asset.clone(), self.record.clone()));
        }
    }
}

/// The update manager of a copy Velopack installed; none in a development build or any other copy.
fn installed_manager() -> Option<UpdateManager> {
    if cfg!(debug_assertions) || graft_core::program_folder::updates_off().is_some() {
        return None;
    }
    let prerelease = env!("CARGO_PKG_VERSION").contains('-');
    match UpdateManager::new(GithubSource::new(REPOSITORY, None, prerelease), None, None) {
        Ok(manager) => Some(manager),
        Err(e) => {
            tracing::debug!(target: "graft", "no updates for this copy: {e}");
            None
        }
    }
}

/// The check and the download, on their own thread (both block on the network).
fn fetch(manager: &UpdateManager, have: Option<&str>, tx: &async_channel::Sender<Msg>) {
    let info = match manager.check_for_updates() {
        Ok(UpdateCheck::UpdateAvailable(info))
            if have != Some(info.TargetFullRelease.Version.as_str()) =>
        {
            info
        }
        Ok(_) => {
            let _ = tx.send_blocking(Msg::UpToDate);
            return;
        }
        Err(e) => {
            let _ = tx.send_blocking(Msg::Failed(e.to_string()));
            return;
        }
    };
    let _ = tx.send_blocking(Msg::Found(info.TargetFullRelease.Version.clone()));
    let (progress, percents) = std::sync::mpsc::channel::<i16>();
    let forward = tx.clone();
    std::thread::spawn(move || {
        for p in percents {
            let _ = forward.send_blocking(Msg::Progress(p));
        }
    });
    let msg = match manager.download_updates(&info, Some(progress)) {
        Ok(()) => Msg::Ready(Box::new(info.TargetFullRelease.clone())),
        Err(e) => Msg::Failed(e.to_string()),
    };
    let _ = tx.send_blocking(msg);
}

/// After the window has closed and the engine (with its Python workers) has stopped: start the updater
/// when Restart to Update asked for it. It waits for this process to exit, applies the update and starts
/// the new version. First the user's files leave the folder it replaces; when one cannot, or the updater
/// does not go, this version starts again and says so.
pub fn apply_on_exit() {
    let Some((manager, asset, record)) = ARMED.lock().ok().and_then(|mut a| a.take()) else {
        return;
    };
    // An AppImage starts the new version itself, without what would keep the old one's runtime (`restart`).
    #[cfg(target_os = "linux")]
    let image = std::env::var_os("APPIMAGE").map(PathBuf::from);
    #[cfg(not(target_os = "linux"))]
    let image: Option<PathBuf> = None;
    if let Err(why) = graft_core::program_folder::before_update() {
        tracing::error!(target: "graft", "{why}");
        start_again(image.as_deref());
        return;
    }
    hand_over_or(&manager, &asset, image.as_deref(), &record, || {
        start_again(image.as_deref())
    });
}

/// Hands `asset` to the updater, which waits for this process to end; when it does not start, or has ended
/// already, `again` starts the present program. The version is noted in `record` for the next start.
fn hand_over_or(
    manager: &UpdateManager,
    asset: &VelopackAsset,
    image: Option<&Path>,
    record: &Path,
    again: impl FnOnce(),
) {
    if let Err(e) = graft_types::fs_util::write_atomic(record, asset.Version.as_bytes()) {
        tracing::warn!(target: "graft", "{}: {e}", record.display());
    }
    if let Err(why) = hand_over(manager, asset, image) {
        tracing::error!(target: "graft", "{why}");
        again();
    }
}

/// `Err`: the updater is not running, so the present program has to come back.
fn hand_over(
    manager: &UpdateManager,
    asset: &VelopackAsset,
    image: Option<&Path>,
) -> Result<(), String> {
    manager
        .wait_exit_then_apply_updates(asset, false, image.is_none(), Vec::<String>::new())
        .map_err(|e| format!("could not start the updater: {e}"))?;
    #[cfg(target_os = "linux")]
    if let Some(image) = image {
        let pid = restart::updater().filter(|pid| restart::stays(*pid));
        let pid = pid.ok_or("the updater ended at once")?;
        if let Err(e) = restart::start_after(pid, image) {
            tracing::error!(target: "graft", "could not start Graft again: {e}");
        }
    }
    Ok(())
}

/// The version noted by the last hand over, when the program that runs now is not it. The note is used up.
fn failed_update(record: &Path, running: &str) -> Option<String> {
    let noted = std::fs::read_to_string(record).ok()?;
    let _ = graft_types::fs_util::remove_file(record);
    let noted = noted.trim();
    (!noted.is_empty() && noted != running).then(|| noted.to_owned())
}

/// The present program starts again once this process has ended.
fn start_again(image: Option<&Path>) {
    let exe = image.map(Path::to_path_buf);
    let Some(exe) = exe.or_else(|| std::env::current_exe().ok()) else {
        return;
    };
    #[cfg(target_os = "linux")]
    let started = restart::start_after(std::process::id(), &exe);
    // `Update.exe` waits for this process; without it the program starts beside the one that ends.
    #[cfg(not(target_os = "linux"))]
    let started = {
        let root = exe.parent().and_then(Path::parent);
        let waited = root.map(|root| {
            std::process::Command::new(root.join("Update.exe"))
                .args(["start", "--waitPid", &std::process::id().to_string()])
                .spawn()
        });
        match waited {
            Some(Ok(child)) => Ok(child),
            _ => std::process::Command::new(&exe).spawn(),
        }
    };
    if let Err(e) = started {
        tracing::error!(target: "graft", "could not start Graft again: {e}");
    }
}
