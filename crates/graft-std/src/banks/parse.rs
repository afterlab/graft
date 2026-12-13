//! The bank text syntax.

/// Entries of a bank file or a `RandomChoice.bank` text.
///
/// - Lines starting with `#` are comments (`\#` starts a line with a literal `#`).
/// - Without a line that is exactly `---`, every non-empty line is one entry (trimmed).
/// - With one, the text is blocks separated by `---` lines and each block is one entry, so an entry
///   may span several lines (indentation inside it is kept; blank lines around it are dropped).
pub fn parse_bank(text: &str) -> Vec<String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let blocks = text.lines().any(|l| l.trim() == "---");
    let mut entries = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let flush = |current: &mut Vec<&str>, entries: &mut Vec<String>| {
        let entry = current.join("\n");
        let entry = entry.trim();
        if !entry.is_empty() {
            entries.push(entry.to_owned());
        }
        current.clear();
    };
    for raw in text.lines() {
        let line = raw.trim_end();
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            continue;
        }
        let line = if trimmed.starts_with("\\#") {
            &trimmed[1..]
        } else {
            line
        };
        match (blocks, trimmed == "---") {
            (true, true) => flush(&mut current, &mut entries),
            (true, false) => current.push(line),
            (false, _) if !line.trim().is_empty() => entries.push(line.trim().to_owned()),
            _ => {}
        }
    }
    if blocks {
        flush(&mut current, &mut entries);
    }
    entries
}
