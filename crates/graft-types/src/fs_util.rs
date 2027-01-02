//! File helpers every crate shares: hashing, atomic writes, UTC timestamps and byte sizes.

use sha2::{Digest, Sha256};
use std::{
    fs, io,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::SystemTime,
};

/// Lower-case hex SHA-256 of a file. Returns `ErrorKind::Interrupted` once `cancel` is set.
pub fn sha256_file(path: &Path, cancel: Option<&AtomicBool>) -> io::Result<String> {
    sha256_file_while(path, &|_| {
        !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    })
}

/// The same, asking `go` before each piece, with how many bytes were read since the last time: it may wait, and
/// `false` ends the work with `ErrorKind::Interrupted`.
pub fn sha256_file_while(path: &Path, go: &dyn Fn(u64) -> bool) -> io::Result<String> {
    let mut read = 0;
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        if !go(read) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "hashing cancelled",
            ));
        }
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read = n as u64;
    }
    Ok(hex(&hasher.finalize()))
}

/// Lower-case hex of a digest.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Writes `bytes` to a sibling temporary file, flushes it and renames it over `path`, so a reader
/// (another process, a crash) never sees half a file. Parent folders are created.
///
/// A link is followed: it stays, and the file it leads to is replaced (a link that leads nowhere is an error). A file
/// that is there keeps its mode.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_with(path, bytes, false)
}

/// [`write_atomic`] for files only this user may read (mode 0600 on Unix).
pub fn write_atomic_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_with(path, bytes, true)
}

fn write_with(path: &Path, bytes: &[u8], private: bool) -> io::Result<()> {
    let linked;
    let path = match fs::symlink_metadata(path) {
        Ok(m) if m.is_symlink() => {
            linked = canonicalize(path)?;
            &linked
        }
        _ => path,
    };
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    // Unique per process and call: two writers of the same file never rename each other's half.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(
        ".tmp-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(tmp);
    let written = (|| {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        let mode = {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let there = || {
                fs::metadata(path)
                    .map(|m| m.permissions().mode() & 0o7777)
                    .ok()
            };
            let mode = if private { Some(0o600) } else { there() };
            // Nobody else reads it before it has its mode.
            if mode.is_some() {
                opts.mode(0o600);
            }
            mode.map(fs::Permissions::from_mode)
        };
        #[cfg(not(unix))]
        let _ = private;
        let mut f = opts.open(&tmp)?;
        #[cfg(unix)]
        if let Some(mode) = mode {
            f.set_permissions(mode)?;
        }
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        // Retried on Windows: a reader or a scanner holding `path` makes the replace fail for a moment.
        rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = remove_file(&tmp);
    }
    written
}

/// Windows errors that mean "someone has this file open right now": `ERROR_ACCESS_DENIED` (5),
/// `ERROR_SHARING_VIOLATION` (32) and `ERROR_LOCK_VIOLATION` (33).
#[cfg(windows)]
fn busy(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(5 | 32 | 33))
}

/// Runs `op` and, on Windows, runs it again with a growing pause (about 2.5 s in all) while it fails
/// because the file is busy. Elsewhere `op` runs once.
///
/// Why: on Windows a file that is open cannot be replaced, renamed or deleted unless every opener
/// allowed it, and antivirus scanners, the search indexer and backup tools open a file that was just
/// written (a downloaded `uv.exe`, a model, a cache entry) for a moment without allowing it. A process
/// that has just exited (a stopped worker, uv) also releases its handles a little later than it
/// exits. Linux has no such sharing rule, so the first attempt there is the only one.
pub fn retry_busy<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    #[cfg(windows)]
    {
        use std::time::Duration;
        let mut pause = Duration::from_millis(20);
        for _ in 0..9 {
            match op() {
                Err(e) if busy(&e) => {
                    std::thread::sleep(pause);
                    pause = (pause * 2).min(Duration::from_millis(500));
                }
                other => return other,
            }
        }
    }
    op()
}

/// `fs::rename`, retried while Windows reports either file busy ([`retry_busy`]).
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    retry_busy(|| fs::rename(from, to))
}

/// `fs::remove_file`, retried while Windows reports the file busy ([`retry_busy`]).
pub fn remove_file(path: &Path) -> io::Result<()> {
    retry_busy(|| fs::remove_file(path))
}

/// `fs::remove_dir_all`, retried while Windows reports a file in it busy ([`retry_busy`]); a retry
/// continues with what the last attempt left.
pub fn remove_dir_all(path: &Path) -> io::Result<()> {
    retry_busy(|| fs::remove_dir_all(path))
}

/// `path` without the Windows verbatim prefix (`\\?\C:\…` becomes `C:\…`, `\\?\UNC\server\…`
/// becomes `\\server\…`) when the plain form means the same file: under 260 characters and free of
/// the names and trailing dots or spaces only the verbatim form can address. Unchanged elsewhere.
///
/// Why: `fs::canonicalize` returns the verbatim form on Windows. Handed to uv (an editable source
/// in a generated `pyproject.toml`), Python, Explorer or an agent's config, that prefix is either
/// refused or kept in every path derived from it, so a path that leaves this process is simplified.
pub fn simplify(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let (plain, rest) = if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        (format!(r"\\{rest}"), rest.to_owned())
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        let drive = rest.as_bytes();
        if drive.len() < 3
            || !drive[0].is_ascii_alphabetic()
            || drive[1] != b':'
            || drive[2] != b'\\'
        {
            return path.to_path_buf();
        }
        (rest.to_owned(), rest[3..].to_owned())
    } else {
        return path.to_path_buf();
    };
    let reserved = |part: &str| {
        let stem = part
            .split('.')
            .next()
            .unwrap_or_default()
            .to_ascii_uppercase();
        matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.as_bytes()[3].is_ascii_digit())
    };
    let plain_ok = plain.len() < 260
        && rest.split('\\').all(|part| {
            !part.ends_with(['.', ' '])
                && !reserved(part)
                && !part.contains(['/', '<', '>', '"', '|', '?', '*'])
        });
    if plain_ok {
        PathBuf::from(plain)
    } else {
        path.to_path_buf()
    }
}

/// `fs::canonicalize` (absolute, links resolved) in the plain form where it can be ([`simplify`]).
pub fn canonicalize(path: &Path) -> io::Result<PathBuf> {
    fs::canonicalize(path).map(|p| simplify(&p))
}

/// The current UTC time as RFC 3339 (`2026-12-12T10:30:00Z`).
pub fn rfc3339_now() -> String {
    rfc3339(SystemTime::now())
}

/// `at` in RFC 3339, UTC, to the second.
pub fn rfc3339(at: SystemTime) -> String {
    let secs = at
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// The UTC date of `time` as `2026-12-12`.
pub fn date_label(time: SystemTime) -> String {
    let secs = time
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian (Howard Hinnant's algorithm).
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

/// A byte count in decimal units, as every size Graft prints: `512 B`, `3.4 kB`, `91.6 MB`, `6.9 GB`.
pub fn size_label(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// Graphics memory and RAM as they are sold and as every system counts them, a GB being 2^30 bytes: `812 MB`, `6.1 GB`.
/// Files and disks are in decimal units ([`size_label`]).
pub fn memory_label(bytes: u64) -> String {
    match bytes {
        0 => "0 MB".to_owned(),
        // 1023.6 MB would round to "1024 MB".
        _ if bytes < (1 << 30) - (1 << 19) => {
            format!("{:.0} MB", bytes as f64 / f64::from(1 << 20))
        }
        _ => format!("{:.1} GB", gigabytes(bytes)),
    }
}

/// The memory of a graphics card as it stands on its box: "24 GB", where the driver tells a little less.
pub fn card_label(total: u64) -> String {
    format!("{:.0} GB", gigabytes(total).round())
}

fn gigabytes(memory: u64) -> f64 {
    memory as f64 / f64::from(1 << 30)
}

#[cfg(test)]
mod tests {
    /// What the driver says of the usual cards, in MiB.
    #[test]
    fn a_card_has_the_memory_it_is_sold_with() {
        let sold = [
            (6144, 6),
            (8188, 8),
            (10240, 10),
            (12282, 12),
            (16311, 16),
            (16376, 16),
            (24564, 24),
            (32607, 32),
        ];
        for (mib, gb) in sold {
            assert_eq!(super::card_label(mib << 20), format!("{gb} GB"));
        }
        assert_eq!(super::memory_label(3 << 29), "1.5 GB");
        assert_eq!(super::memory_label(300 << 20), "300 MB");
        assert_eq!(super::memory_label((1 << 30) - 1), "1.0 GB");
        assert_eq!(super::memory_label(0), "0 MB");
    }

    #[test]
    fn a_date_is_the_utc_day() {
        let at = |s| std::time::UNIX_EPOCH + std::time::Duration::from_secs(s);
        assert_eq!(super::date_label(at(0)), "1970-01-01");
        assert_eq!(super::date_label(at(1_781_568_000 - 1)), "2026-06-15");
        assert_eq!(super::date_label(at(1_781_568_000)), "2026-06-16");
    }

    use super::*;

    #[test]
    fn simplify_drops_the_verbatim_prefix_only_where_it_is_safe() {
        let s = |p: &str| simplify(Path::new(p)).to_string_lossy().into_owned();
        assert_eq!(
            s(r"\\?\C:\Users\a\graft\python"),
            r"C:\Users\a\graft\python"
        );
        assert_eq!(s(r"\\?\UNC\server\share\x"), r"\\server\share\x");
        // Only the verbatim form can name these.
        assert_eq!(s(r"\\?\C:\dir\nul"), r"\\?\C:\dir\nul");
        assert_eq!(s(r"\\?\C:\dir\trailing. "), r"\\?\C:\dir\trailing. ");
        assert_eq!(s(r"\\?\Volume{0}\x"), r"\\?\Volume{0}\x");
        let long = format!(r"\\?\C:\{}", "a".repeat(300));
        assert_eq!(s(&long), long);
        // Plain paths are left alone.
        assert_eq!(s("/srv/graft"), "/srv/graft");
        assert_eq!(s(r"C:\x"), r"C:\x");
    }

    #[test]
    fn write_atomic_replaces_an_existing_file() {
        let dir = std::env::temp_dir().join(format!("graft-fs-util-{}", std::process::id()));
        let file = dir.join("a.json");
        write_atomic(&file, b"one").unwrap();
        write_atomic(&file, b"two").unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"two");
        remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    /// A settings file or workflow that is a link into a synced folder stays one.
    #[cfg(unix)]
    #[test]
    fn writing_follows_a_link_and_keeps_the_mode() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("graft-fs-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("synced")).unwrap();
        let (real, link) = (dir.join("synced/config.toml"), dir.join("config.toml"));
        fs::write(&real, b"old").unwrap();
        set_mode(&real, 0o600);
        symlink("synced/config.toml", &link).unwrap();
        for write in [write_atomic, write_atomic_private] {
            write(&link, b"new").unwrap();
            assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
            assert_eq!(fs::read(&real).unwrap(), b"new");
            assert_eq!(mode(&real), 0o600);
        }
        // A mode that others gave a file stays, but for a private file.
        set_mode(&real, 0o664);
        write_atomic(&real, b"more").unwrap();
        assert_eq!(mode(&real), 0o664);
        write_atomic_private(&real, b"secret").unwrap();
        assert_eq!(mode(&real), 0o600);
        // A link that leads nowhere is an error, and nothing is made in its place.
        fs::remove_file(&real).unwrap();
        assert!(write_atomic(&link, b"lost").is_err());
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert!(!real.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The Windows case [`retry_busy`] exists for: the target is held open without delete sharing
    /// (as a scanner does) and released a moment later; the rename then succeeds.
    #[cfg(windows)]
    #[test]
    fn rename_waits_for_a_file_held_open_without_sharing() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = std::env::temp_dir().join(format!("graft-fs-busy-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (from, to) = (dir.join("new"), dir.join("target"));
        fs::write(&from, b"new").unwrap();
        fs::write(&to, b"old").unwrap();
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&to)
            .unwrap();
        assert!(
            fs::rename(&from, &to).is_err(),
            "a held file cannot be replaced"
        );
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            drop(held);
        });
        rename(&from, &to).unwrap();
        release.join().unwrap();
        assert_eq!(fs::read(&to).unwrap(), b"new");
        remove_dir_all(&dir).unwrap();
    }
}
