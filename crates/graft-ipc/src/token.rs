//! The connection token: 32 random bytes, hex encoded, in a user-only file.

use crate::endpoint::{info_path, restrict_file, token_path};
use rand::Rng;
use std::{io, path::Path};

/// Writes a fresh token (replacing any old one) and returns it.
pub fn create(data_dir: &Path) -> io::Result<String> {
    let mut bytes = [0u8; 32];
    rand::rng().fill(&mut bytes);
    let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    write_private(&token_path(data_dir), token.as_bytes())?;
    Ok(token)
}

/// `Ok(None)` when no engine ever wrote one.
pub fn read(data_dir: &Path) -> io::Result<Option<String>> {
    match std::fs::read_to_string(token_path(data_dir)) {
        Ok(t) => Ok(Some(t.trim().to_string())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn remove(data_dir: &Path) {
    let _ = std::fs::remove_file(token_path(data_dir));
    let _ = std::fs::remove_file(info_path(data_dir));
}

/// Compares without an early exit on the first differing byte.
pub fn matches(expected: &str, presented: &str) -> bool {
    let (a, b) = (expected.as_bytes(), presented.as_bytes());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().min(b.len()) {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut file = opts.open(&tmp)?;
    restrict_file(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    // Retried on Windows: another process reading the file (a client finding the endpoint) or a scanner
    // makes the replace fail for a moment.
    graft_types::fs_util::rename(&tmp, path)?;
    Ok(())
}
