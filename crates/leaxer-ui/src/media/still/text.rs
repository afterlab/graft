//! Text files: the first lines of a bounded read, and how many more there are.

use std::{fs::File, io::Read, path::Path};

/// Bytes read from a file at most.
const MAX_READ: u64 = 1 << 20;
/// Lines kept (contract §6: the first 200 lines).
pub const MAX_LINES: usize = 200;
/// A line longer than this is cut.
const MAX_LINE_CHARS: usize = 2000;
/// Used before a file is read: the average line, to guess how many lines a file of this size has.
const AVG_LINE_BYTES: u64 = 40;

#[derive(Clone, Debug)]
pub struct TextData {
    pub lines: Vec<String>,
    /// Lines beyond `lines`.
    pub more: usize,
    /// The file is larger than the read bound: `more` is a lower bound.
    pub approximate: bool,
}

impl TextData {
    /// "… 188 more lines".
    pub fn more_label(&self) -> Option<String> {
        (self.more > 0).then(|| {
            let plus = if self.approximate { "+" } else { "" };
            let noun = if self.more == 1 && !self.approximate {
                "line"
            } else {
                "lines"
            };
            format!("\u{2026} {}{plus} more {noun}", self.more)
        })
    }
}

/// The line count a file of `bytes` probably has, for sizing before the read lands.
pub fn estimate_lines(bytes: u64) -> usize {
    usize::try_from(bytes / AVG_LINE_BYTES + 1).unwrap_or(usize::MAX)
}

pub fn load(path: &Path) -> Result<TextData, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let total = file.metadata().map_err(|e| e.to_string())?.len();
    let mut buf = Vec::new();
    file.take(MAX_READ)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.iter().take(4096).any(|b| *b == 0) {
        return Err("not a text file (it contains binary data)".into());
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = Vec::new();
    let mut more = 0;
    for (i, line) in text.lines().enumerate() {
        if i < MAX_LINES {
            lines.push(line.chars().take(MAX_LINE_CHARS).collect());
        } else {
            more += 1;
        }
    }
    Ok(TextData {
        lines,
        more,
        approximate: total > MAX_READ,
    })
}
