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

/// The update the updater applies once the app has quit and its workers have stopped ([`apply_on_exit`]).
static ARMED: Mutex<Option<(UpdateManager, VelopackAsset)>> = Mutex::new(None);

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
}

pub(crate) struct Updates {
    manager: Option<UpdateManager>,
    phase: Phase,
    asset: Option<VelopackAsset>,
    /// The check under way was asked for (Help > Check for Updates): its outcome is said.
    asked: bool,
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
    pub(crate) fn new(cx: &mut Context<Self>) -> Self {
        let mut this = Self {
            manager: installed_manager(),
            phase: Phase::Unavailable,
            asset: None,
            asked: false,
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
        match &self.phase {
            Phase::Ready { .. } => return,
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
        self.phase = Phase::Checking;
        cx.notify();
        let (tx, rx) = async_channel::unbounded();
        let spawned = std::thread::Builder::new()
            .name("graft-update".into())
            .spawn(move || fetch(&manager, &tx));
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

    /// Quit is under way: the ready update goes to the updater when Restart to Update asked for it.
    pub(crate) fn on_quit(&mut self) {
        if self.restart != Restart::OnQuit {
            return;
        }
        if let (Some(manager), Some(asset)) = (&self.manager, &self.asset)
            && let Ok(mut armed) = ARMED.lock()
        {
            *armed = Some((manager.clone(), asset.clone()));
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
fn fetch(manager: &UpdateManager, tx: &async_channel::Sender<Msg>) {
    let info = match manager.check_for_updates() {
        Ok(UpdateCheck::UpdateAvailable(info)) => info,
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
/// the new version. First the user's files leave the folder it replaces; when one cannot, this version
/// starts again and says which.
pub fn apply_on_exit() {
    let Some((manager, asset)) = ARMED.lock().ok().and_then(|mut a| a.take()) else {
        return;
    };
    if let Err(why) = graft_core::program_folder::before_update() {
        tracing::error!(target: "graft", "{why}");
        start_again();
        return;
    }
    // An AppImage starts the new version itself, without what would keep the old one's runtime (`restart`).
    #[cfg(target_os = "linux")]
    let image = std::env::var_os("APPIMAGE").map(std::path::PathBuf::from);
    #[cfg(not(target_os = "linux"))]
    let image: Option<std::path::PathBuf> = None;
    if let Err(e) =
        manager.wait_exit_then_apply_updates(&asset, false, image.is_none(), Vec::<String>::new())
    {
        tracing::error!(target: "graft", "could not start the updater: {e}");
        return;
    }
    #[cfg(target_os = "linux")]
    if let Some(image) = image {
        match restart::updater().map(|pid| restart::start_after(pid, &image)) {
            Some(Ok(_)) => {}
            Some(Err(e)) => tracing::error!(target: "graft", "could not start Graft again: {e}"),
            None => {
                tracing::error!(target: "graft", "the updater ended at once: start Graft again")
            }
        }
    }
}

/// The installed program starts again once this process has ended: `Update.exe` waits for that.
fn start_again() {
    let exe = std::env::current_exe();
    let updater = exe.as_deref().ok().and_then(|e| e.parent()?.parent());
    if let Some(updater) = updater.map(|root| root.join("Update.exe"))
        && let Err(e) = std::process::Command::new(updater)
            .args(["start", "--waitPid", &std::process::id().to_string()])
            .spawn()
    {
        tracing::error!(target: "graft", "could not start Graft again: {e}");
    }
}
