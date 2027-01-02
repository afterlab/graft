//! Graft's one downloader (declared models here, the pinned uv in graft-workers): one file over HTTPS
//! into a `.part` file, resumed with a range request after a dropped connection (and across runs),
//! hashed while it arrives (the bytes already on disk first), checked against its size and sha256. A
//! Hugging Face token, when given, is sent only to huggingface.co and never appears in an error or a
//! log line.

use super::{
    DownloadError, ErrorKind,
    going::{ATTEMPTS, CHECKING, Here, Tries},
};
use graft_types::fs_util::{self, size_label};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
/// No byte for this long counts as a dropped connection (the attempt then resumes).
const STALL_TIMEOUT: Duration = Duration::from_secs(45);
const BUF: usize = 256 * 1024;

pub fn agent() -> ureq::Agent {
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

/// What one file fetch reports: bytes on disk so far (resumed bytes included).
pub struct Sink<'a> {
    pub progress: &'a dyn Fn(u64),
    pub note: &'a dyn Fn(String),
    pub cancel: &'a AtomicBool,
}

/// Fetches `url` into `part` until it holds `size` bytes with the expected sha256. A part that does
/// not verify is downloaded once more from scratch before the error is reported.
pub fn fetch(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    part: &Path,
    size: u64,
    sha256: &str,
    sink: &Sink<'_>,
) -> Result<(), DownloadError> {
    let second = Duration::from_secs(1);
    fetch_within(agent, url, token, part, size, sha256, sink, second)
}

/// [`fetch`] with another length of a second between its attempts.
#[allow(clippy::too_many_arguments)]
fn fetch_within(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    part: &Path,
    size: u64,
    sha256: &str,
    sink: &Sink<'_>,
    second: Duration,
) -> Result<(), DownloadError> {
    for round in 0..2 {
        let digest = fetch_once(agent, url, token, part, size, sink, Tries::new(second))?;
        if digest == sha256 {
            return Ok(());
        }
        let _ = fs_util::remove_file(part);
        if round == 1 {
            return Err(DownloadError::new(
                ErrorKind::Checksum,
                format!("{}: sha256 {digest}, expected {sha256}", file_label(part)),
            ));
        }
        (sink.note)(format!(
            "{} did not match its sha256; downloading it again",
            file_label(part)
        ));
    }
    unreachable!()
}

fn file_label(part: &Path) -> String {
    part.file_name()
        .map(|n| n.to_string_lossy().trim_end_matches(".part").to_owned())
        .unwrap_or_default()
}

/// Downloads until the part is complete and returns its sha256. Each attempt goes on from the bytes on disk.
fn fetch_once(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    part: &Path,
    size: u64,
    sink: &Sink<'_>,
    mut tries: Tries,
) -> Result<String, DownloadError> {
    let mut last: Option<DownloadError> = None;
    let mut here = Here::default();
    loop {
        if sink.cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        let mut have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if have > size {
            fs_util::remove_file(part).map_err(|e| io_error("restarting the download file", e))?;
            have = 0;
        }
        if !tries.another(have) {
            return Err(last.unwrap_or_else(|| {
                DownloadError::new(ErrorKind::Network, "the download did not complete")
            }));
        }
        if let Some(wait) = tries.wait() {
            (sink.note)(format!(
                "connection lost, retrying in {wait} s (attempt {} of {ATTEMPTS}); {} of {} kept",
                tries.number(),
                size_label(have),
                size_label(size)
            ));
            tries.pause(sink.cancel)?;
        }
        // The bytes already on disk enter the hash first.
        let checking = || (sink.note)(CHECKING.into());
        let have = here.catch_up(part, have, sink.cancel, &checking)?;
        if have == size {
            (sink.progress)(size);
            return Ok(here.digest());
        }
        if have > 0 && tries.number() == 1 {
            (sink.note)(format!(
                "resuming {} at {} of {}",
                file_label(part),
                size_label(have),
                size_label(size)
            ));
        }
        match get(agent, url, token, part, have, size, &mut here, sink) {
            Ok(done) if done == size => return Ok(here.digest()),
            Ok(done) => {
                last = Some(DownloadError::new(
                    ErrorKind::Network,
                    format!(
                        "the connection closed after {} of {}",
                        size_label(done),
                        size_label(size)
                    ),
                ))
            }
            Err(e) if e.kind.is_transient() => last = Some(e),
            Err(e) => return Err(e),
        }
    }
}

pub(super) fn cancelled() -> DownloadError {
    DownloadError::new(
        ErrorKind::Cancelled,
        "the download was cancelled; what arrived is kept and resumes next time",
    )
}

/// The sha256 of a file; `None` when `cancel` came first.
pub(super) fn hash_of(path: &Path, cancel: &AtomicBool) -> std::io::Result<Option<String>> {
    let (mut file, mut hasher) = (File::open(path)?, Sha256::new());
    let mut buf = vec![0u8; BUF];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        match file.read(&mut buf)? {
            0 => return Ok(Some(hex(hasher))),
            n => hasher.update(&buf[..n]),
        }
    }
}

fn hex(h: Sha256) -> String {
    graft_types::fs_util::hex(&h.finalize())
}

fn io_error(what: &str, e: std::io::Error) -> DownloadError {
    let full = e.raw_os_error() == Some(28)
        || e.kind() == std::io::ErrorKind::StorageFull
        || e.raw_os_error() == Some(112);
    DownloadError::new(
        if full {
            ErrorKind::DiskFull
        } else {
            ErrorKind::Io
        },
        format!("{what}: {e}"),
    )
}

/// True for the hosts a Hugging Face token may be sent to.
fn token_host(url: &str) -> bool {
    let rest = url.strip_prefix("https://").unwrap_or("");
    let host = rest.split(['/', '?', '#', ':']).next().unwrap_or_default();
    host == "huggingface.co" || host.ends_with(".huggingface.co")
}

/// One request from byte `have` on; returns the bytes on disk afterwards. A server that ignores the
/// range restarts the file.
#[allow(clippy::too_many_arguments)]
fn get(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    part: &Path,
    have: u64,
    size: u64,
    here: &mut Here,
    sink: &Sink<'_>,
) -> Result<u64, DownloadError> {
    let mut req = agent.get(url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    if let Some(t) = token.filter(|_| token_host(url)) {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    // ureq's errors name the URL and the cause, never request headers.
    let resp = req
        .call()
        .map_err(|e| DownloadError::new(classify(&e), format!("{}: {e}", strip_query(url))))?;
    let status = resp.status().as_u16();
    let mut done = match status {
        206 => have,
        200 => 0,
        416 => return Ok(have),
        401 | 403 => {
            let why = if token.is_some() {
                "the source refused the Hugging Face token (accept the model's terms on its page, or check the token)"
            } else {
                "the source needs a Hugging Face token: accept the model's terms on its page, then set a token with `graft models token set`"
            };
            return Err(DownloadError::new(
                ErrorKind::Unauthorized,
                format!("HTTP {status}: {why}"),
            ));
        }
        404 => {
            return Err(DownloadError::new(
                ErrorKind::NotFound,
                format!(
                    "{}: HTTP 404 (the file or revision is gone)",
                    strip_query(url)
                ),
            ));
        }
        429 | 500..=599 => {
            return Err(DownloadError::new(
                ErrorKind::Network,
                format!("the server answered HTTP {status}"),
            ));
        }
        other => {
            return Err(DownloadError::new(
                ErrorKind::Other,
                format!("the server answered HTTP {other}"),
            ));
        }
    };
    if let Some(parent) = part.parent() {
        fs::create_dir_all(parent).map_err(|e| io_error("creating the download folder", e))?;
    }
    // A plain write handle, never `append(true)`: on Windows an append handle carries only
    // FILE_APPEND_DATA, and truncating (`set_len`, SetEndOfFile) needs FILE_WRITE_DATA, so every first
    // download there failed with "Access is denied" (os error 5). Linux allows ftruncate on an O_APPEND
    // file, which hid it. The position is set explicitly instead: the resume offset after a 206, 0 after
    // a 200. `set_len(done)` drops whatever lies past the bytes kept (all of them after a 200; nothing
    // after a 206, where `done` is the part's length), so resume and restart behave as before.
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(part)
        .map_err(|e| io_error("opening the download file", e))?;
    let restart = |e| io_error("restarting the download file", e);
    file.set_len(done).map_err(restart)?;
    file.seek(SeekFrom::Start(done)).map_err(restart)?;
    if done == 0 {
        here.restart();
    }
    let mut body = resp.into_body().into_reader();
    let mut buf = vec![0u8; BUF];
    let mut reported = done;
    loop {
        if sink.cancel.load(Ordering::Relaxed) {
            let _ = file.sync_all();
            return Err(cancelled());
        }
        let n = match body.read(&mut buf) {
            Ok(n) => n,
            Err(e) => {
                let _ = file.sync_all();
                (sink.progress)(done);
                return Err(DownloadError::new(
                    ErrorKind::Network,
                    format!("the connection dropped: {e}"),
                ));
            }
        };
        if n == 0 {
            break;
        }
        if done + n as u64 > size {
            return Err(DownloadError::new(
                ErrorKind::Checksum,
                format!("the server sent more than the declared {size} bytes"),
            ));
        }
        file.write_all(&buf[..n])
            .map_err(|e| io_error("writing the download", e))?;
        here.add(&buf[..n]);
        done += n as u64;
        if done - reported >= 1 << 20 || done == size {
            (sink.progress)(done);
            reported = done;
        }
    }
    file.sync_all()
        .map_err(|e| io_error("writing the download", e))?;
    (sink.progress)(done);
    Ok(done)
}

/// Presigned redirect URLs carry credentials in their query; error texts leave it out.
fn strip_query(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

fn classify(e: &ureq::Error) -> ErrorKind {
    let text = e.to_string().to_ascii_lowercase();
    match e {
        ureq::Error::Io(io) if io.raw_os_error() == Some(28) => ErrorKind::DiskFull,
        _ if text.contains("dns") || text.contains("resolve") || text.contains("lookup") => {
            ErrorKind::Offline
        }
        _ if text.contains("proxy") => ErrorKind::Proxy,
        _ if text.contains("certificate") || text.contains("tls") => ErrorKind::Tls,
        _ => ErrorKind::Network,
    }
}

#[cfg(test)]
#[path = "fetch_tests.rs"]
mod tests;
