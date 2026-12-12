//! Downloading the pinned uv into `<data>/bin`: resumable (HTTP range requests on a `.part` file),
//! with connect and stall timeouts, size and sha256 checked against [`super::uv_pin`] before anything
//! is unpacked. Blocking; the manager runs it on a blocking thread.

use super::failure::{self, FailureKind, SetupFailure};
use super::uv_pin::{self, UvArchive};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    time::Duration,
};

/// Attempts per download; each resumes from the bytes already on disk.
const ATTEMPTS: u32 = 4;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// No byte for this long counts as a dropped connection (the attempt then resumes).
const STALL_TIMEOUT: Duration = Duration::from_secs(45);
/// Version file written next to the unpacked uv.
pub(crate) const VERSION_FILE: &str = "uv.version";

/// The uv executable a previous fetch left in `bin`, if it is the pinned version.
pub(crate) fn fetched(bin: &Path) -> Option<PathBuf> {
    let exe = bin.join(crate::platform::exe_name("uv"));
    let version = fs::read_to_string(bin.join(VERSION_FILE)).ok()?;
    (exe.is_file() && version.lines().next() == Some(uv_pin::UV_VERSION)).then_some(exe)
}

/// Any uv a fetch left in `bin` (an older pin included): used when downloads are not allowed.
pub(crate) fn any_fetched(bin: &Path) -> Option<PathBuf> {
    let exe = bin.join(crate::platform::exe_name("uv"));
    exe.is_file().then_some(exe)
}

/// Download, verify and unpack the pinned uv into `bin`. `progress(done, total)` is called as bytes
/// arrive; `note` gets one line per retry. Returns the executable's path.
pub(crate) fn fetch_uv(bin: &Path, progress: &(dyn Fn(u64, u64) + Sync), note: &(dyn Fn(&str) + Sync)) -> Result<PathBuf, SetupFailure> {
    let archive = uv_pin::this_platform().ok_or_else(|| {
        failure::failure(FailureKind::Other, format!("Graft has no pinned uv for {}-{}; set GRAFT_UV to a uv executable", std::env::consts::ARCH, std::env::consts::OS), bin)
    })?;
    let io = |what: &str, e: std::io::Error| {
        let detail = format!("{what}: {e}");
        failure::failure(failure::classify(&detail), detail, bin)
    };
    let staging = bin.join(".download");
    fs::create_dir_all(&staging).map_err(|e| io("creating the download folder", e))?;
    let part = staging.join(format!("{}-{}.part", uv_pin::UV_VERSION, archive.file));
    let url = uv_pin::url(archive);
    // A resumed file that does not verify is downloaded once more from scratch before giving up.
    for round in 0..2 {
        download(&url, &part, archive.size, progress, note, bin)?;
        let digest = sha256_file(&part).map_err(|e| io("reading the download", e))?;
        if digest == archive.sha256 {
            break;
        }
        let _ = fs::remove_file(&part);
        if round == 1 {
            return Err(failure::failure(FailureKind::Checksum, format!("{}: sha256 {digest}, expected {}", archive.file, archive.sha256), bin));
        }
        note(&format!("{} did not match its checksum; downloading it again", archive.file));
    }
    note(&format!("uv {} verified: sha256 {}", uv_pin::UV_VERSION, archive.sha256));
    let exe = unpack(archive, &part, bin).map_err(|e| io("unpacking uv", e))?;
    fs::write(bin.join(VERSION_FILE), format!("{}\n{}\n{}\n", uv_pin::UV_VERSION, archive.file, archive.sha256)).map_err(|e| io("writing the uv version file", e))?;
    let _ = fs::remove_dir_all(&staging);
    Ok(exe)
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_resolve(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(STALL_TIMEOUT))
        .timeout_per_read(Some(STALL_TIMEOUT))
        .http_status_as_error(false)
        .user_agent(concat!("graft/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// Fetch `url` into `part` until it holds `size` bytes, resuming after every dropped connection.
fn download(url: &str, part: &Path, size: u64, progress: &(dyn Fn(u64, u64) + Sync), note: &(dyn Fn(&str) + Sync), bin: &Path) -> Result<(), SetupFailure> {
    let agent = agent();
    let mut last: Option<SetupFailure> = None;
    for attempt in 1..=ATTEMPTS {
        let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if have == size {
            progress(size, size);
            return Ok(());
        }
        if have > size {
            let _ = fs::remove_file(part);
            continue;
        }
        if attempt > 1 {
            let wait = Duration::from_secs(1u64 << (attempt - 1).min(4));
            note(&format!("Connection lost, retrying in {} s (attempt {attempt} of {ATTEMPTS}); {:.1} of {:.1} MB kept", wait.as_secs(), have as f64 / 1e6, size as f64 / 1e6));
            std::thread::sleep(wait);
        }
        match get(&agent, url, part, have, size, progress) {
            Ok(()) => {}
            Err(detail) => {
                let kind = failure::classify(&detail);
                last = Some(failure::failure(kind, format!("{url}: {detail}"), bin));
                if !kind.is_transient() {
                    break;
                }
            }
        }
    }
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have == size {
        return Ok(());
    }
    Err(last.unwrap_or_else(|| failure::failure(FailureKind::Other, format!("{url}: got {have} of {size} bytes"), bin)))
}

/// One request from byte `have` on. A server that ignores the range restarts the file.
fn get(agent: &ureq::Agent, url: &str, part: &Path, have: u64, size: u64, progress: &(dyn Fn(u64, u64) + Sync)) -> Result<(), String> {
    let mut req = agent.get(url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call().map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let mut file = OpenOptions::new().create(true).append(true).open(part).map_err(|e| e.to_string())?;
    let mut done = match status {
        206 => have,
        200 => {
            file.set_len(0).map_err(|e| e.to_string())?;
            file.seek(std::io::SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            0
        }
        416 => return Ok(()),
        other => return Err(format!("the server answered HTTP {other}")),
    };
    let mut body = resp.into_body().into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    let mut reported = done;
    loop {
        let n = body.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        if done - reported >= 512 * 1024 || done == size {
            progress(done, size);
            reported = done;
        }
    }
    file.sync_all().map_err(|e| e.to_string())?;
    progress(done, size);
    Ok(())
}

pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Extract the `uv` executable (only it) and move it into place atomically.
fn unpack(archive: &UvArchive, file: &Path, bin: &Path) -> std::io::Result<PathBuf> {
    let name = crate::platform::exe_name("uv");
    let tmp = bin.join(format!("{name}.new"));
    let found = if archive.is_zip() { unpack_zip(file, &name, &tmp)? } else { unpack_tar_gz(file, &name, &tmp)? };
    if !found {
        return Err(std::io::Error::other(format!("{} holds no {name}", archive.file)));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))?;
    }
    let exe = bin.join(&name);
    // Windows cannot replace a running executable: move the old one aside first.
    if exe.exists() {
        let old = bin.join(format!("{name}.old"));
        let _ = fs::remove_file(&old);
        fs::rename(&exe, &old)?;
    }
    fs::rename(&tmp, &exe)?;
    Ok(exe)
}

fn file_name_is(path: &str, name: &str) -> bool {
    path.rsplit(['/', '\\']).next() == Some(name)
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
