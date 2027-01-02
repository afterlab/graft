//! Locating uv, running it with Graft's environment, and the environment file lock.

use super::EnvError;
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    process::Stdio,
};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};

/// Where uv comes from: `GRAFT_UV` → bundled next to the executable → `uv` on PATH (development).
/// When none is found, the manager downloads the pinned release into `<data>/bin` (`uv_pin`).
#[derive(Clone, Debug, Default)]
pub struct UvLocator {
    pub explicit: Option<PathBuf>,
}

impl UvLocator {
    /// `GRAFT_UV` if set, else the search order of [`UvLocator::locate`].
    pub fn from_env() -> Self {
        Self {
            explicit: std::env::var_os("GRAFT_UV")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
        }
    }

    pub fn locate(&self) -> Result<PathBuf, EnvError> {
        if let Some(path) = &self.explicit {
            return if path.is_file() {
                Ok(path.clone())
            } else {
                Err(EnvError::UvMissing)
            };
        }
        let name = crate::platform::exe_name("uv");
        let bundled = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join(&name)));
        let on_path = std::env::var_os("PATH")
            .map(|paths| {
                std::env::split_paths(&paths)
                    .map(|dir| dir.join(&name))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        bundled
            .into_iter()
            .chain(on_path)
            .find(|p| p.is_file())
            .ok_or(EnvError::UvMissing)
    }
}

/// One uv executable plus the variables every Graft invocation sets.
pub(crate) struct Uv {
    pub exe: PathBuf,
    pub vars: Vec<(String, String)>,
}

/// The last lines uv printed, for error messages.
pub(crate) struct UvFailure {
    pub tail: String,
}

const TAIL_LINES: usize = 40;

impl Uv {
    /// Run `uv <args>` in `cwd`, handing every output line to `on_line` as it appears.
    pub(crate) async fn run(
        &self,
        args: &[&str],
        cwd: &Path,
        on_line: &(dyn Fn(&str) + Sync),
    ) -> Result<(), UvFailure> {
        let mut cmd = tokio::process::Command::new(&self.exe);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        // An activated venv or a user-level project override must never redirect Graft's install.
        // A user's uv settings must never point Graft at a system Python either.
        for var in [
            "VIRTUAL_ENV",
            "UV_PROJECT_ENVIRONMENT",
            "CONDA_PREFIX",
            "PYTHONHOME",
            "PYTHONPATH",
            "UV_SYSTEM_PYTHON",
            "UV_BREAK_SYSTEM_PACKAGES",
            "UV_PYTHON_INSTALL_REGISTRY",
            "UV_PYTHON_BIN_DIR",
        ] {
            cmd.env_remove(var);
        }
        cmd.envs(self.vars.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        // Windows: no console window flashing up for every uv step (the app is a windowed program).
        graft_types::process::hide_console(cmd.as_std_mut());
        let mut child = cmd.spawn().map_err(|e| UvFailure {
            tail: format!("cannot start uv: {e}"),
        })?;
        if let Err(e) = crate::platform::adopt_tokio(&child) {
            tracing::warn!("uv is not in the worker job (it may outlive Graft): {e}");
        }
        let tail = std::sync::Mutex::new(VecDeque::with_capacity(TAIL_LINES));
        // uv names the error first and explains it after: a long explanation must not push that line out.
        let error = std::sync::Mutex::new(None::<String>);
        let record = |line: &str| {
            on_line(line);
            let start = line.trim_start().to_ascii_lowercase();
            if start.starts_with("error") || start.starts_with('×') {
                crate::lock(&error).get_or_insert_with(|| line.to_string());
            }
            let mut t = crate::lock(&tail);
            if t.len() == TAIL_LINES {
                t.pop_front();
            }
            t.push_back(line.to_string());
        };
        let (out, err) = (child.stdout.take(), child.stderr.take());
        tokio::join!(pump(out, &record), pump(err, &record));
        let status = child.wait().await.map_err(|e| UvFailure {
            tail: e.to_string(),
        })?;
        if status.success() {
            Ok(())
        } else {
            let mut lines: Vec<String> = crate::lock(&tail).iter().cloned().collect();
            if let Some(line) = crate::lock(&error).take().filter(|l| !lines.contains(l)) {
                lines.insert(0, line);
            }
            Err(UvFailure {
                tail: format!(
                    "uv {} failed ({status}):\n{}",
                    args.join(" "),
                    lines.join("\n")
                ),
            })
        }
    }
}

async fn pump<R: AsyncRead + Unpin>(stream: Option<R>, record: &(dyn Fn(&str) + Sync)) {
    let Some(stream) = stream else { return };
    let mut lines = BufReader::new(stream).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        record(line.trim_end());
    }
}

/// An exclusive lock on a file next to the environment, held while it is created or updated, so
/// two Graft processes (app and headless CLI) never run uv on the same environment at once.
pub(crate) struct FileLock(File);

impl FileLock {
    pub(crate) async fn acquire(path: PathBuf) -> std::io::Result<Self> {
        tokio::task::spawn_blocking(move || {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)?;
            file.lock()?;
            Ok(FileLock(file))
        })
        .await
        .map_err(std::io::Error::other)?
    }

    /// The lock without waiting; `None` while another holds it.
    pub(crate) fn try_acquire(path: &Path) -> std::io::Result<Option<Self>> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(FileLock(file))),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(e)) => Err(e),
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}
