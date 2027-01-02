//! The pictures of workflows and results the assistant looked at: files the chat shows at the line of that step, and the program of
//! another vendor is sent. They go with their chat, and the oldest when there are many.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use std::{
    io,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// More of them are only kept until the next one is written.
const KEPT: usize = 200;

fn folder(data_dir: &Path) -> PathBuf {
    data_dir.join("assistant").join("views")
}

/// Writes one, as the tool gave it (PNG in base64).
pub(super) fn keep(data_dir: &Path, picture: &str) -> io::Result<PathBuf> {
    let png = STANDARD.decode(picture).map_err(io::Error::other)?;
    write(data_dir, &png, "image/png")
}

/// Writes one of this type, PNG or JPEG.
pub(super) fn write(data_dir: &Path, picture: &[u8], mime: &str) -> io::Result<PathBuf> {
    let folder = folder(data_dir);
    std::fs::create_dir_all(&folder)?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let ending = if mime == "image/jpeg" { "jpg" } else { "png" };
    let name = format!("{:020}.{ending}", now.map_or(0, |d| d.as_nanos()));
    let path = folder.join(name);
    std::fs::write(&path, picture)?;
    // Their names sort by time.
    let all = std::fs::read_dir(&folder)?.flatten().map(|f| f.path());
    let mut all: Vec<PathBuf> = all.collect();
    all.sort();
    for old in &all[..all.len().saturating_sub(KEPT)] {
        let _ = std::fs::remove_file(old);
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_the_newest_are_kept() {
        let dir = std::env::temp_dir().join(format!("graft-views-{}", std::process::id()));
        let first = super::keep(&dir, "AAAA").unwrap();
        let all = || std::fs::read_dir(super::folder(&dir)).unwrap().count();
        for _ in 1..super::KEPT {
            super::keep(&dir, "AAAA").unwrap();
        }
        assert!(first.exists());
        let last = super::keep(&dir, "AAAA").unwrap();
        assert!(all() <= super::KEPT && last.exists() && !first.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
