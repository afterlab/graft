//! ffmpeg for the media nodes, offered by the setup. Graft does not bundle ffmpeg: it uses the one
//! configured (`[media]`, `GRAFT_FFMPEG`), the one on PATH, or one it downloaded into `<data>/bin/ffmpeg`.
//! Windows has no package manager most people use, so the setup downloads a pinned release (size and
//! sha256 checked, the same downloader as uv); other systems get the command for their package manager.

use super::failure::{self, FailureKind, SetupFailure};
use graft_registry::download::{self, ErrorKind};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

/// The pinned Windows build (the "essentials" release of https://www.gyan.dev/ffmpeg/builds/, GPL, which
/// holds `ffmpeg.exe` and `ffprobe.exe`). To bump: set the version, the size (`curl -sIL <url>`) and the
/// hash from `<url>.sha256`.
const WINDOWS_URL: &str =
    "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip";
const WINDOWS_SHA256: &str = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd";
const WINDOWS_SIZE: u64 = 119_467_219;

/// What the setup shows when no ffmpeg is found.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FfmpegOffer {
    /// Graft can download one into its own folder (Windows).
    pub downloadable: bool,
    /// Bytes of that download, 0 when it cannot.
    pub bytes: u64,
    /// One sentence: what to run (or that Graft installs it), shown under the offer.
    pub hint: String,
}

/// Where a downloaded ffmpeg lives.
pub fn managed_dir(bin: &Path) -> PathBuf {
    bin.join("ffmpeg")
}

/// The ffmpeg and ffprobe Graft downloaded, when both are there.
pub fn managed(bin: &Path) -> Option<(PathBuf, PathBuf)> {
    let dir = managed_dir(bin);
    let (a, b) = (
        dir.join(crate::platform::exe_name("ffmpeg")),
        dir.join(crate::platform::exe_name("ffprobe")),
    );
    (a.is_file() && b.is_file()).then_some((a, b))
}

fn on_path(name: &str) -> bool {
    let exe = crate::platform::exe_name(name);
    std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(&exe).is_file()))
}

/// `None` when an ffmpeg and ffprobe are already usable (`GRAFT_FFMPEG`/`GRAFT_FFPROBE`, PATH, or a
/// downloaded one); else what to offer.
pub fn offer(bin: &Path) -> Option<FfmpegOffer> {
    let env_set = |v: &str| std::env::var_os(v).is_some_and(|p| Path::new(&p).is_file());
    if (env_set("GRAFT_FFMPEG") && env_set("GRAFT_FFPROBE"))
        || (on_path("ffmpeg") && on_path("ffprobe"))
        || managed(bin).is_some()
    {
        return None;
    }
    Some(if cfg!(windows) {
        FfmpegOffer {
            downloadable: true,
            bytes: WINDOWS_SIZE,
            hint: "Graft downloads ffmpeg into its own folder; nothing is installed system-wide."
                .into(),
        }
    } else {
        FfmpegOffer {
            downloadable: false,
            bytes: 0,
            hint: format!(
                "Install it with your package manager: {}",
                package_command()
            ),
        }
    })
}

/// The install command for this system's package manager.
fn package_command() -> &'static str {
    if cfg!(target_os = "macos") {
        return "brew install ffmpeg";
    }
    let release = fs::read_to_string("/etc/os-release").unwrap_or_default();
    command_for(&release)
}

fn command_for(os_release: &str) -> &'static str {
    let ids: Vec<&str> = os_release
        .lines()
        .filter(|l| l.starts_with("ID=") || l.starts_with("ID_LIKE="))
        .flat_map(|l| {
            l.split_once('=')
                .map(|(_, v)| v.trim_matches('"'))
                .unwrap_or("")
                .split(' ')
        })
        .collect();
    let has = |x: &str| ids.contains(&x);
    if has("arch") {
        "sudo pacman -S ffmpeg"
    } else if has("debian") || has("ubuntu") {
        "sudo apt install ffmpeg"
    } else if has("fedora") || has("rhel") {
        "sudo dnf install ffmpeg-free (or ffmpeg from RPM Fusion)"
    } else if has("opensuse") || has("suse") {
        "sudo zypper install ffmpeg"
    } else {
        "install the ffmpeg package (it must provide ffmpeg and ffprobe)"
    }
}

/// Downloads and unpacks the pinned Windows build into `<bin>/ffmpeg`; returns the two executables.
/// Blocking (the caller runs it on a blocking thread); `progress(done, total)` gets bytes on disk.
pub fn install(
    bin: &Path,
    progress: &(dyn Fn(u64, u64) + Sync),
    note: &(dyn Fn(&str) + Sync),
) -> Result<(PathBuf, PathBuf), SetupFailure> {
    if !cfg!(windows) {
        return Err(failure::failure(
            FailureKind::Other,
            format!(
                "Graft does not download ffmpeg on this system: {}",
                package_command()
            ),
            bin,
        ));
    }
    let io = |what: &str, e: std::io::Error| {
        let detail = format!("{what}: {e}");
        failure::failure(failure::classify(&detail), detail, bin)
    };
    let staging = staging(bin);
    fs::create_dir_all(&staging).map_err(|e| io("creating the download folder", e))?;
    let part = staging.join("ffmpeg.zip.part");
    let on_bytes = |done: u64| progress(done, WINDOWS_SIZE);
    let on_note = |line: String| note(&line);
    let never = AtomicBool::new(false);
    let sink = download::Sink {
        progress: &on_bytes,
        note: &on_note,
        cancel: &never,
    };
    download::fetch(
        &download::agent(),
        WINDOWS_URL,
        None,
        &part,
        WINDOWS_SIZE,
        WINDOWS_SHA256,
        &sink,
    )
    .map_err(|e| {
        let kind = match e.kind {
            ErrorKind::Offline => FailureKind::Offline,
            ErrorKind::Proxy => FailureKind::Proxy,
            ErrorKind::Tls => FailureKind::Certificate,
            ErrorKind::Checksum => FailureKind::Checksum,
            ErrorKind::DiskFull => FailureKind::DiskFull,
            _ => failure::classify(&e.message),
        };
        failure::failure(kind, e.message, bin)
    })?;
    note(&format!("ffmpeg verified: sha256 {WINDOWS_SHA256}"));
    let dir = managed_dir(bin);
    fs::create_dir_all(&dir).map_err(|e| io("creating the ffmpeg folder", e))?;
    let mut zip =
        zip::ZipArchive::new(File::open(&part).map_err(|e| io("opening the download", e))?)
            .map_err(|e| io("reading the download", std::io::Error::other(e)))?;
    let mut paths = Vec::new();
    for name in ["ffmpeg", "ffprobe"] {
        let exe = crate::platform::exe_name(name);
        let mut found = false;
        for i in 0..zip.len() {
            let mut entry = zip
                .by_index(i)
                .map_err(|e| io("reading the download", std::io::Error::other(e)))?;
            let path = entry.name().map(|n| n.into_owned()).unwrap_or_default();
            if entry.is_file() && path.rsplit(['/', '\\']).next() == Some(exe.as_str()) {
                let tmp = dir.join(format!("{exe}.new"));
                let mut dst = File::create(&tmp).map_err(|e| io("writing ffmpeg", e))?;
                std::io::copy(&mut entry, &mut dst).map_err(|e| io("writing ffmpeg", e))?;
                dst.sync_all().map_err(|e| io("writing ffmpeg", e))?;
                drop(dst);
                let to = dir.join(&exe);
                graft_types::fs_util::rename(&tmp, &to).map_err(|e| io("placing ffmpeg", e))?;
                paths.push(to);
                found = true;
                break;
            }
        }
        if !found {
            return Err(io(
                "unpacking ffmpeg",
                std::io::Error::other(format!("the download holds no {exe}")),
            ));
        }
    }
    if let Err(e) = fetched_all(bin) {
        tracing::warn!("{}: {e}", staging.display());
    }
    let (b, a) = (
        paths.pop().unwrap_or_default(),
        paths.pop().unwrap_or_default(),
    );
    Ok((a, b))
}

/// Where the download of ffmpeg lies while it comes.
fn staging(bin: &Path) -> PathBuf {
    bin.join(".download-ffmpeg")
}

/// Removes that folder, once what came is in its place.
fn fetched_all(bin: &Path) -> std::io::Result<()> {
    graft_types::fs_util::remove_dir_all(&staging(bin))
}

#[cfg(test)]
mod tests {
    use super::{command_for, fetched_all, staging};

    /// The first setup on Windows downloads both at once, and uv is done first.
    #[test]
    fn what_uv_leaves_behind_is_not_the_download_of_ffmpeg() {
        let bin = std::env::temp_dir().join(format!("graft-staging-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bin);
        let uv = crate::env::uv_pin::staging(&bin);
        for (folder, part) in [(staging(&bin), "ffmpeg.zip.part"), (uv, "uv.part")] {
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(part), b"half").unwrap();
        }
        crate::env::uv_pin::fetched_all(&bin).unwrap();
        assert!(staging(&bin).join("ffmpeg.zip.part").is_file());
        std::fs::create_dir_all(crate::env::uv_pin::staging(&bin)).unwrap();
        fetched_all(&bin).unwrap();
        assert!(crate::env::uv_pin::staging(&bin).is_dir());
        let _ = std::fs::remove_dir_all(&bin);
    }

    #[test]
    fn package_command_follows_the_distribution() {
        assert_eq!(command_for("ID=arch\n"), "sudo pacman -S ffmpeg");
        assert_eq!(
            command_for("ID=linuxmint\nID_LIKE=\"ubuntu debian\"\n"),
            "sudo apt install ffmpeg"
        );
        assert!(command_for("ID=fedora\n").contains("dnf"));
    }
}
