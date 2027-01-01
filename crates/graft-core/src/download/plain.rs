//! One file from a plain HTTPS link that publishes no hash: into `.<name>.download/file.part` next to the
//! destination, resumed with a range request after a dropped connection (and across runs), hashed while
//! it arrives (the bytes already on disk first), then moved into place. The sha256 it computed is
//! returned so the registry records it; an expected hash, when there is one, is checked. Without one the server's own
//! mark of the file (`ETag`, else its date) is kept beside the part, so that two versions of it are never joined, and a
//! weights file that ends before its last tensor is refused.

use graft_registry::download::{DownloadError, ErrorKind, agent};
use graft_types::fs_util::{self, size_label};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const ATTEMPTS: u32 = 6;
const BUF: usize = 256 * 1024;

type OnBytes<'a> = dyn Fn(u64, u64, Option<String>) + 'a;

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

fn cancelled() -> DownloadError {
    DownloadError::new(
        ErrorKind::Cancelled,
        "the download was cancelled; what arrived is kept and resumes next time",
    )
}

fn clean(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

/// Fetches `url` into `dest`; `size` 0 = not known in advance. Returns the file's sha256.
pub(super) fn fetch(
    url: &str,
    dest: &Path,
    size: u64,
    expected: Option<&str>,
    cancel: &AtomicBool,
    on_bytes: &OnBytes<'_>,
) -> Result<String, DownloadError> {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent = dest.parent().unwrap_or(dest);
    let staging = parent.join(format!(".{name}.download"));
    let part = staging.join("file.part");
    let mark = staging.join("file.mark");
    fs::create_dir_all(&staging).map_err(|e| io_error("creating the download folder", e))?;
    let agent = agent();
    let started = Instant::now();
    let mut last: Option<DownloadError> = None;
    let mut total = size;
    let mut finished = None;
    for attempt in 1..=ATTEMPTS {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        if attempt > 1 {
            let wait = Duration::from_secs(1u64 << attempt.min(5));
            let have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            on_bytes(
                have,
                0,
                Some(format!(
                    "connection lost, retrying in {} s (attempt {attempt} of {ATTEMPTS})",
                    wait.as_secs()
                )),
            );
            let mut waited = Duration::ZERO;
            while waited < wait && !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                waited += Duration::from_millis(200);
            }
        }
        let have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let mut hasher = Sha256::new();
        if have > 0 {
            let mut f =
                File::open(&part).map_err(|e| io_error("reading the partial download", e))?;
            std::io::copy(&mut (&mut f).take(have), &mut hasher)
                .map_err(|e| io_error("reading the partial download", e))?;
        }
        if total > 0 && have == total {
            finished = Some(hasher);
            break;
        }
        let mut req = agent.get(url);
        let known = fs::read_to_string(&mark).ok().filter(|m| !m.is_empty());
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
            if let Some(known) = &known {
                req = req.header("If-Range", known);
            }
        }
        let resp = match req.call() {
            Ok(r) => r,
            Err(e) => {
                last = Some(DownloadError::new(
                    ErrorKind::Network,
                    format!("{}: {e}", clean(url)),
                ));
                continue;
            }
        };
        let status = resp.status().as_u16();
        let length: Option<u64> = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse().ok());
        let header = |name: &str| {
            let value = resp.headers().get(name)?.to_str().ok()?.trim();
            (!value.is_empty()).then(|| value.to_owned())
        };
        // A weak tag does not promise the same bytes.
        let strong = header("etag").filter(|t| !t.starts_with("W/"));
        let now = strong.or_else(|| header("last-modified"));
        let page = header("content-type").is_some_and(|t| t.starts_with("text/html"));
        if status == 200 && page {
            return Err(DownloadError::new(
                ErrorKind::Other,
                format!("{} is a web page, not a file", clean(url)),
            ));
        }
        if status == 206 && known.is_some() && now.is_some() && known != now {
            // The file changed, and the server did not notice.
            let _ = fs_util::remove_file(&part);
            last = Some(DownloadError::new(
                ErrorKind::Network,
                "the file changed while it was downloaded",
            ));
            continue;
        }
        let mut done = match status {
            206 => {
                let whole = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.rsplit('/').next())
                    .and_then(|v| v.trim().parse::<u64>().ok());
                if let Some(w) = whole {
                    total = w;
                }
                have
            }
            200 => {
                if let Some(l) = length {
                    total = l;
                }
                hasher = Sha256::new();
                let _ = fs::write(&mark, now.as_deref().unwrap_or_default());
                0
            }
            416 => {
                // Nothing past what we have: the part is complete, unless the server's file has another length.
                let whole = header("content-range")
                    .and_then(|v| v.rsplit('/').next()?.trim().parse::<u64>().ok());
                if whole.is_some_and(|w| w != have) {
                    let _ = fs_util::remove_file(&part);
                    continue;
                }
                total = have;
                finished = Some(hasher);
                break;
            }
            401 | 403 => {
                return Err(DownloadError::new(
                    ErrorKind::Unauthorized,
                    format!(
                        "{}: HTTP {status}: the server wants you signed in",
                        clean(url)
                    ),
                ));
            }
            404 | 410 => {
                return Err(DownloadError::new(
                    ErrorKind::NotFound,
                    format!("{}: HTTP {status} (the file is gone)", clean(url)),
                ));
            }
            429 | 500..=599 => {
                last = Some(DownloadError::new(
                    ErrorKind::Network,
                    format!("the server answered HTTP {status}"),
                ));
                continue;
            }
            other => {
                return Err(DownloadError::new(
                    ErrorKind::Other,
                    format!("{}: the server answered HTTP {other}", clean(url)),
                ));
            }
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&part)
            .map_err(|e| io_error("opening the download file", e))?;
        file.set_len(done)
            .map_err(|e| io_error("restarting the download file", e))?;
        file.seek(SeekFrom::Start(done))
            .map_err(|e| io_error("restarting the download file", e))?;
        let start_done = done;
        let mut body = resp.into_body().into_reader();
        let mut buf = vec![0u8; BUF];
        let mut reported = Instant::now();
        let dropped = loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = file.sync_all();
                return Err(cancelled());
            }
            let n = match body.read(&mut buf) {
                Ok(0) => break None,
                Ok(n) => n,
                Err(e) => break Some(e),
            };
            if total > 0 && done + n as u64 > total {
                let _ = fs_util::remove_file(&part);
                return Err(DownloadError::new(
                    ErrorKind::Checksum,
                    format!("the server sent more than the announced {total} bytes"),
                ));
            }
            file.write_all(&buf[..n])
                .map_err(|e| io_error("writing the download", e))?;
            hasher.update(&buf[..n]);
            done += n as u64;
            if reported.elapsed() >= Duration::from_millis(250) {
                reported = Instant::now();
                let rate = ((done - start_done) as f64 / started.elapsed().as_secs_f64().max(0.001))
                    as u64;
                on_bytes(done, rate, None);
            }
        };
        file.sync_all()
            .map_err(|e| io_error("writing the download", e))?;
        on_bytes(done, 0, None);
        match dropped {
            None if total == 0 || done == total => {
                total = done;
                finished = Some(hasher);
                break;
            }
            None => {
                last = Some(DownloadError::new(
                    ErrorKind::Network,
                    format!(
                        "the connection closed after {} of {}",
                        size_label(done),
                        size_label(total)
                    ),
                ))
            }
            Some(e) => {
                last = Some(DownloadError::new(
                    ErrorKind::Network,
                    format!("the connection dropped: {e}"),
                ))
            }
        }
    }
    let Some(hasher) = finished else {
        return Err(last.unwrap_or_else(|| {
            DownloadError::new(ErrorKind::Network, "the download did not complete")
        }));
    };
    let digest = fs_util::hex(&hasher.finalize());
    if size > 0 && total != size {
        let _ = fs_util::remove_file(&part);
        return Err(DownloadError::new(
            ErrorKind::Checksum,
            format!(
                "{name} has another size than its source announced: {}, not {}. Retry fetches it again.",
                fs_util::size_label(total),
                fs_util::size_label(size)
            ),
        ));
    }
    if let Some(want) = expected
        && !want.eq_ignore_ascii_case(&digest)
    {
        let _ = fs_util::remove_file(&part);
        return Err(DownloadError::new(
            ErrorKind::Checksum,
            format!("{name}: sha256 {digest}, expected {want}"),
        ));
    }
    if name.ends_with(".safetensors") && graft_registry::is_cut(&part) {
        let _ = fs_util::remove_file(&part);
        return Err(DownloadError::new(
            ErrorKind::Checksum,
            format!("{name} ends before its last tensor: only a piece of it came"),
        ));
    }
    fs::create_dir_all(parent).map_err(|e| io_error("creating the model folder", e))?;
    fs_util::rename(&part, dest).map_err(|e| io_error(&format!("moving {name} into place"), e))?;
    let _ = fs_util::remove_dir_all(&staging);
    Ok(digest)
}
