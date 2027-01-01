//! A log file with a size cap: a full one becomes `<name>.earlier.log`, in place of the one before it, and a new one
//! goes on, so a session keeps its last lines and never more than twice the cap.

use crate::asset_names::hide_names;
use std::{
    fs::{File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};

pub struct LogFile {
    path: PathBuf,
    cap: u64,
    open: Mutex<Open>,
}

struct Open {
    /// None while it is renamed, and after it could not be opened again.
    file: Option<File>,
    bytes: u64,
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

/// `graft.log` → `graft.earlier.log`.
fn earlier(path: &Path) -> PathBuf {
    path.with_extension("earlier.log")
}

impl LogFile {
    /// Starts an empty log at `path`; the full part of an earlier session goes.
    pub fn create(path: PathBuf, cap: u64) -> io::Result<Self> {
        let _ = std::fs::remove_file(earlier(&path));
        let file = open(&path)?;
        let bytes = file.metadata()?.len();
        Ok(Self {
            path,
            cap,
            open: Mutex::new(Open {
                file: Some(file),
                bytes,
            }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends whole lines, without the names of assets.
    pub fn append(&self, text: &[u8]) -> io::Result<()> {
        let words = String::from_utf8_lossy(text);
        let text = hide_names(&words);
        let text = text.as_bytes();
        let mut log = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let size = text.len() as u64;
        if log.bytes > 0 && log.bytes + size > self.cap {
            log.file = None; // Windows renames no open file
            if std::fs::rename(&self.path, earlier(&self.path)).is_err() {
                // Another program has it open: its lines go, the cap holds.
                File::create(&self.path)?;
            }
            log.bytes = 0;
        }
        if log.file.is_none() {
            log.file = Some(open(&self.path)?);
        }
        if let Some(file) = &mut log.file {
            file.write_all(text)?;
            log.bytes += size;
        }
        Ok(())
    }
}

impl Write for &LogFile {
    fn write(&mut self, text: &[u8]) -> io::Result<usize> {
        self.append(text).map(|()| text.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_session_keeps_its_last_lines_under_the_cap() {
        let dir = std::env::temp_dir().join(format!("graft-log-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("graft.log");
        std::fs::write(dir.join("graft.earlier.log"), "of another session").unwrap();
        let log = LogFile::create(path.clone(), 1000).unwrap();
        assert!(!dir.join("graft.earlier.log").exists());
        for n in 0..500 {
            log.append(format!("line {n}\n").as_bytes()).unwrap();
        }
        let now = std::fs::read_to_string(&path).unwrap();
        let before = std::fs::read_to_string(dir.join("graft.earlier.log")).unwrap();
        assert!(now.len() <= 1000 && before.len() <= 1000);
        assert!(now.ends_with("line 499\n"));
        let lines: Vec<&str> = before.lines().chain(now.lines()).collect();
        let first = 500 - lines.len();
        let all = lines
            .iter()
            .zip(first..)
            .all(|(l, n)| *l == format!("line {n}"));
        assert!(all, "no line is lost or cut in between");
        log.append(&[b'x'; 5000]).unwrap(); // a line over the cap is written whole
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 5000);
        log.append(b"Deleted @mira.\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "Deleted @….\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
