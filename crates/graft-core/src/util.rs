//! Small helpers shared by the facade: atomic file writes, UTC timestamps, id generation.

use crate::CoreError;
use std::{fmt::Display, fs, io, path::Path, sync::Mutex, sync::MutexGuard, time::SystemTime};

/// Lock a std mutex, recovering the data if a panicking task poisoned it (every critical section
/// leaves the state consistent).
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn io_err(what: impl Display, e: impl Display) -> CoreError {
    CoreError::Io { message: format!("{what}: {e}") }
}

pub(crate) fn other(message: impl Into<String>) -> CoreError {
    CoreError::Other { message: message.into() }
}

/// Writes `bytes` to a sibling temporary file and renames it over `path`, so a reader (another
/// process, a crash) never sees half a file.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp-{}", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// The current UTC time as RFC 3339 (`2026-12-12T10:30:00Z`).
pub(crate) fn rfc3339_now() -> String {
    let secs = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// A short unique id with a one-letter prefix (`d3f9a1c07b2e`).
pub(crate) fn short_id(prefix: char) -> String {
    let u = uuid::Uuid::now_v7().simple().to_string();
    format!("{prefix}{}", &u[u.len() - 12..])
}
