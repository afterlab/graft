//! The uv release Graft downloads when no uv is configured (`GRAFT_UV`), bundled next to the
//! executable or on PATH, and fetching it. This file is the only place the pinned version and its
//! checksums live.
//!
//! To bump uv: choose a release on https://github.com/astral-sh/uv/releases, set [`UV_VERSION`],
//! and for every row below copy the hash from the release's `<archive>.sha256` file and the archive
//! size (`curl -sIL <url> | grep -i content-length`). Then download at least the Linux and Windows
//! x86_64 archives and check `sha256sum` agrees with the published files. Graft refuses an archive
//! whose size or hash differs, so a wrong row fails loudly on first use, never silently. A uv that an
//! older Graft fetched into `<data>/bin` is replaced the next time downloads are allowed.

use super::failure::{self, FailureKind, SetupFailure};
use graft_registry::download::{self, ErrorKind};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

/// The pinned uv release.
pub(crate) const UV_VERSION: &str = "0.13.12";

/// Where releases are downloaded from; `GRAFT_UV_DOWNLOAD_URL` points it at a mirror with the same
/// layout (`<base>/<version>/<archive>`). The checksums still apply.
pub(crate) const UV_RELEASES: &str = "https://github.com/astral-sh/uv/releases/download";

/// One release archive of the pinned version.
#[derive(Clone, Copy, Debug)]
pub struct UvArchive {
    /// Rust target triple the archive is built for.
    pub target: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
    /// Archive size in bytes.
    pub size: u64,
}

impl UvArchive {
    pub fn is_zip(&self) -> bool {
        self.file.ends_with(".zip")
    }
}

/// uv 0.13.12, every archive Graft can run on.
pub(crate) const UV_ARCHIVES: &[UvArchive] = &[
    UvArchive {
        target: "x86_64-unknown-linux-gnu",
        file: "uv-x86_64-unknown-linux-gnu.tar.gz",
        sha256: "0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee",
        size: 17_324_785,
    },
    UvArchive {
        target: "x86_64-pc-windows-msvc",
        file: "uv-x86_64-pc-windows-msvc.zip",
        sha256: "12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d",
        size: 15_723_714,
    },
    UvArchive {
        target: "aarch64-unknown-linux-gnu",
        file: "uv-aarch64-unknown-linux-gnu.tar.gz",
        sha256: "33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc",
        size: 16_358_414,
    },
    UvArchive {
        target: "aarch64-pc-windows-msvc",
        file: "uv-aarch64-pc-windows-msvc.zip",
        sha256: "7c824762c7e6b38f30b3284876b58aa891373e67b759f9b70e0dfc2b4d2e2765",
        size: 16_003_579,
    },
    UvArchive {
        target: "aarch64-apple-darwin",
        file: "uv-aarch64-apple-darwin.tar.gz",
        sha256: "d905e1a64548255c3ed1235fc933e5f7d0d5b7351d2b458c715d47577fe1412c",
        size: 14_648_604,
    },
    UvArchive {
        target: "x86_64-apple-darwin",
        file: "uv-x86_64-apple-darwin.tar.gz",
        sha256: "ed4e96c5b2c69dc1d3f0866ad5e3b659eeb6bd3e0f2dcf60b7c7d8fa39e77e72",
        size: 17_673_278,
    },
];

/// The archive for the platform this build runs on (any C library on Linux: uv's gnu build is the
/// one Graft supports there).
pub(crate) fn this_platform() -> Option<&'static UvArchive> {
    let arch = std::env::consts::ARCH;
    let os = match std::env::consts::OS {
        "linux" => "unknown-linux-gnu",
        "windows" => "pc-windows-msvc",
        "macos" => "apple-darwin",
        _ => return None,
    };
    let target = format!("{arch}-{os}");
    UV_ARCHIVES.iter().find(|a| a.target == target)
}

/// The download URL of `archive` (a mirror when `GRAFT_UV_DOWNLOAD_URL` is set).
pub fn url(archive: &UvArchive) -> String {
    let base = std::env::var("GRAFT_UV_DOWNLOAD_URL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| UV_RELEASES.to_string());
    format!(
        "{}/{UV_VERSION}/{}",
        base.trim_end_matches('/'),
        archive.file
    )
}

/// Version file written next to the unpacked uv.
const VERSION_FILE: &str = "uv.version";

/// The uv executable a previous fetch left in `bin`, if it is the pinned version.
pub(crate) fn fetched(bin: &Path) -> Option<PathBuf> {
    let exe = bin.join(crate::platform::exe_name("uv"));
    let version = fs::read_to_string(bin.join(VERSION_FILE)).ok()?;
    (exe.is_file() && version.lines().next() == Some(UV_VERSION)).then_some(exe)
}

/// Any uv a fetch left in `bin` (an older pin included): used when downloads are not allowed.
pub(crate) fn any_fetched(bin: &Path) -> Option<PathBuf> {
    let exe = bin.join(crate::platform::exe_name("uv"));
    exe.is_file().then_some(exe)
}

/// Downloads the pinned uv into `bin` with Graft's one downloader (resumable, size and sha256
/// checked before anything is unpacked), then unpacks it. `progress(done, total)` gets the bytes on
/// disk; `note` one line per retry or resume. Blocking; the manager runs it on a blocking thread.
pub(crate) fn fetch_uv(
    bin: &Path,
    progress: &(dyn Fn(u64, u64) + Sync),
    note: &(dyn Fn(&str) + Sync),
) -> Result<PathBuf, SetupFailure> {
    let archive = this_platform().ok_or_else(|| {
        failure::failure(
            FailureKind::Other,
            format!(
                "Graft has no pinned uv for {}-{}; set GRAFT_UV to a uv executable",
                std::env::consts::ARCH,
                std::env::consts::OS
            ),
            bin,
        )
    })?;
    let io = |what: &str, e: std::io::Error| {
        let detail = format!("{what}: {e}");
        failure::failure(failure::classify(&detail), detail, bin)
    };
    let staging = staging(bin);
    fs::create_dir_all(&staging).map_err(|e| io("creating the download folder", e))?;
    let part = staging.join(format!("{UV_VERSION}-{}.part", archive.file));
    let on_bytes = |done: u64| progress(done, archive.size);
    let on_note = |line: String| note(&line);
    let never = AtomicBool::new(false);
    let sink = download::Sink {
        progress: &on_bytes,
        note: &on_note,
        cancel: &never,
    };
    download::fetch(
        &download::agent(),
        &url(archive),
        None,
        &part,
        archive.size,
        archive.sha256,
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
    note(&format!(
        "uv {UV_VERSION} verified: sha256 {}",
        archive.sha256
    ));
    let exe = unpack(archive, &part, bin).map_err(|e| io("unpacking uv", e))?;
    fs::write(
        bin.join(VERSION_FILE),
        format!("{UV_VERSION}\n{}\n{}\n", archive.file, archive.sha256),
    )
    .map_err(|e| io("writing the uv version file", e))?;
    // Retried: on Windows a scanner may still be reading the archive that just arrived.
    if let Err(e) = fetched_all(bin) {
        tracing::warn!("{}: {e}", staging.display());
    }
    Ok(exe)
}

/// Where the download of uv lies while it comes.
pub(super) fn staging(bin: &Path) -> PathBuf {
    bin.join(".download-uv")
}

/// Removes that folder, once what came is in its place.
pub(super) fn fetched_all(bin: &Path) -> std::io::Result<()> {
    graft_types::fs_util::remove_dir_all(&staging(bin))
}

/// Extracts the `uv` executable (only it) and moves it into place atomically.
fn unpack(archive: &UvArchive, file: &Path, bin: &Path) -> std::io::Result<PathBuf> {
    let name = crate::platform::exe_name("uv");
    let tmp = bin.join(format!("{name}.new"));
    if !unpack_one(file, archive.is_zip(), &name, &tmp)? {
        return Err(std::io::Error::other(format!(
            "{} holds no {name}",
            archive.file
        )));
    }
    let exe = bin.join(&name);
    // Windows cannot replace or delete a running executable, but can rename it: the old uv moves aside
    // under a name no earlier update used (an older `uv.exe.old-…` may itself still be running, and then
    // can be neither removed nor replaced), and the ones no longer running are cleared.
    if exe.exists() {
        sweep_old(bin, &name);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let old = bin.join(format!("{name}.old-{}-{stamp}", std::process::id()));
        graft_types::fs_util::rename(&exe, &old)?;
    }
    // Retried on Windows: antivirus scanners open a freshly written .exe for a moment without sharing.
    graft_types::fs_util::rename(&tmp, &exe)?;
    Ok(exe)
}

/// Removes the uv executables earlier updates moved aside; one still running stays until next time.
fn sweep_old(bin: &Path, name: &str) {
    let prefix = format!("{name}.old");
    for entry in fs::read_dir(bin).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn file_name_is(path: &str, name: &str) -> bool {
    path.rsplit(['/', '\\']).next() == Some(name)
}

/// Takes the program `name`, and only it, out of a zip or tar.gz archive into `out`, ready to run. `false`: not in there.
pub fn unpack_one(file: &Path, zip: bool, name: &str, out: &Path) -> std::io::Result<bool> {
    let found = match zip {
        true => unpack_zip(file, name, out)?,
        false => unpack_tar_gz(file, name, out)?,
    };
    #[cfg(unix)]
    if found {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(out, fs::Permissions::from_mode(0o755))?;
    }
    Ok(found)
}

fn unpack_tar_gz(file: &Path, name: &str, out: &Path) -> std::io::Result<bool> {
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(File::open(file)?));
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.to_string_lossy().into_owned();
        if entry.header().entry_type().is_file() && file_name_is(&path, name) {
            let mut dst = File::create(out)?;
            std::io::copy(&mut entry, &mut dst)?;
            dst.sync_all()?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn unpack_zip(file: &Path, name: &str, out: &Path) -> std::io::Result<bool> {
    let mut zip = zip::ZipArchive::new(File::open(file)?).map_err(std::io::Error::other)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(std::io::Error::other)?;
        let path = entry.name().map(|n| n.into_owned()).unwrap_or_default();
        if entry.is_file() && file_name_is(&path, name) {
            let mut dst = File::create(out)?;
            std::io::copy(&mut entry, &mut dst)?;
            dst.sync_all()?;
            return Ok(true);
        }
    }
    Ok(false)
}
