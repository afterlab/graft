//! ffmpeg / ffprobe discovery and process construction (contract §7), the same order as the worker:
//! config `[media] ffmpeg` / `ffprobe` (passed in by the host through [`configure`]), environment
//! `GRAFT_FFMPEG` / `GRAFT_FFPROBE`, then `PATH` (`ffmpeg.exe` on Windows). Processes start from
//! an argument vector, never a shell string; user paths go in as `file:` URLs so a name starting with
//! `-` is never read as an option; on Windows no console window opens and long paths get the
//! `\\?\\` prefix.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Mutex, PoisonError},
};

use super::MediaError;

pub const CONFIG_KEY_FFMPEG: &str = "[media] ffmpeg";
pub const CONFIG_KEY_FFPROBE: &str = "[media] ffprobe";
pub const ENV_FFMPEG: &str = "GRAFT_FFMPEG";
pub const ENV_FFPROBE: &str = "GRAFT_FFPROBE";

/// Paths from the host's config (`[media]` table), when it has them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MediaConfig {
    pub ffmpeg: Option<PathBuf>,
    pub ffprobe: Option<PathBuf>,
}

/// The resolved binaries and the ffmpeg version line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FfmpegPaths {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub version: String,
}

struct State {
    config: MediaConfig,
    resolved: Option<FfmpegPaths>,
}

static STATE: Mutex<State> = Mutex::new(State {
    config: MediaConfig {
        ffmpeg: None,
        ffprobe: None,
    },
    resolved: None,
});

/// Set the config-layer paths (the host calls this when its config exposes `[media]`); the next
/// [`ffmpeg`] call resolves again.
pub fn configure(config: MediaConfig) {
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    state.config = config;
    state.resolved = None;
}

/// The resolved ffmpeg and ffprobe; resolved once and logged once, then cached.
pub fn ffmpeg() -> Result<FfmpegPaths, MediaError> {
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(paths) = &state.resolved {
        return Ok(paths.clone());
    }
    let ffmpeg = find("ffmpeg", state.config.ffmpeg.as_deref(), ENV_FFMPEG, None).ok_or(
        MediaError::Missing {
            tool: "ffmpeg",
            config_key: CONFIG_KEY_FFMPEG,
        },
    )?;
    let ffprobe = find(
        "ffprobe",
        state.config.ffprobe.as_deref(),
        ENV_FFPROBE,
        ffmpeg.parent(),
    )
    .ok_or(MediaError::Missing {
        tool: "ffprobe",
        config_key: CONFIG_KEY_FFPROBE,
    })?;
    let version = version_line(&ffmpeg)?;
    tracing::info!(ffmpeg = %ffmpeg.display(), ffprobe = %ffprobe.display(), %version, "media: ffmpeg resolved");
    let paths = FfmpegPaths {
        ffmpeg,
        ffprobe,
        version,
    };
    state.resolved = Some(paths.clone());
    Ok(paths)
}

/// Config path, then the environment variable, then a sibling of the other binary, then `PATH`.
fn find(
    tool: &str,
    configured: Option<&Path>,
    env: &str,
    sibling_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(path) = configured {
        return is_file(path).then(|| path.to_path_buf());
    }
    if let Some(value) = graft_types::legacy::env_var_os(env).filter(|v| !v.is_empty()) {
        let path = PathBuf::from(value);
        return is_file(&path).then_some(path);
    }
    let names = exe_names(tool);
    let sibling =
        sibling_dir.and_then(|dir| names.iter().map(|n| dir.join(n)).find(|p| is_file(p)));
    sibling.or_else(|| {
        let path = std::env::var_os("PATH")?;
        std::env::split_paths(&path)
            .flat_map(|dir| names.iter().map(move |n| dir.join(n)))
            .find(|p| is_file(p))
    })
}

fn exe_names(tool: &str) -> Vec<OsString> {
    if cfg!(windows) {
        vec![format!("{tool}.exe").into(), tool.into()]
    } else {
        vec![tool.into()]
    }
}

fn is_file(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file())
}

fn version_line(ffmpeg: &Path) -> Result<String, MediaError> {
    let out = command(ffmpeg)
        .args(["-hide_banner", "-version"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| MediaError::Spawn {
            tool: "ffmpeg",
            reason: e.to_string(),
        })?;
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text.lines().next().unwrap_or_default().trim().to_owned())
}

/// A process for `program` with no console window on Windows. Arguments are added by the caller.
pub fn command(program: &Path) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// ffmpeg with the quiet, non-interactive options every Graft run uses.
pub fn ffmpeg_command(paths: &FfmpegPaths) -> Command {
    let mut cmd = command(&paths.ffmpeg);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error"]);
    cmd
}

/// ffprobe with the same quiet options.
pub fn ffprobe_command(paths: &FfmpegPaths) -> Command {
    let mut cmd = command(&paths.ffprobe);
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    cmd
}

/// A user path as an input/output argument: a `file:` URL (never parsed as an option or as another
/// protocol), with the Windows long-path prefix when the path needs it.
pub fn file_arg(path: &Path) -> OsString {
    let mut arg = OsString::from("file:");
    arg.push(long_path(path).as_os_str());
    arg
}

#[cfg(windows)]
fn long_path(path: &Path) -> PathBuf {
    const MAX_PATH: usize = 260;
    let raw = path.as_os_str();
    let text = raw.to_string_lossy();
    if path.is_absolute() && raw.len() >= MAX_PATH && !text.starts_with(r"\\?\") {
        if let Some(unc) = text.strip_prefix(r"\\") {
            return PathBuf::from(format!(r"\\?\UNC\{unc}"));
        }
        return PathBuf::from(format!(r"\\?\{text}"));
    }
    path.to_path_buf()
}

#[cfg(not(windows))]
fn long_path(path: &Path) -> PathBuf {
    path.to_path_buf()
}
