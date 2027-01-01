//! Writes the user config file (`<config dir>/graft/config.toml`): one key changes, every other table, key, comment and the
//! file's layout stays.

use std::path::Path;
pub use toml_edit::value;
use toml_edit::{DocumentMut, Item};

/// Reads the file (missing: empty), applies `change`, writes it back (temp file, then rename).
pub fn update(file: &Path, change: impl FnOnce(&mut DocumentMut)) -> Result<(), String> {
    let mut doc: DocumentMut = match std::fs::read_to_string(file) {
        Ok(text) => text
            .parse()
            .map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => DocumentMut::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    change(&mut doc);
    graft_types::fs_util::write_atomic(file, doc.to_string().as_bytes())
        .map_err(|e| format!("{}: {e}", file.display()))
}

/// Sets `[table] key`, creating the table when missing (a value of that name that is not a table is
/// replaced).
pub fn set(doc: &mut DocumentMut, table: &str, key: &str, item: Item) {
    if !doc.get(table).is_some_and(Item::is_table_like) {
        doc[table] = toml_edit::table();
    }
    if let Some(t) = doc[table].as_table_like_mut() {
        t.insert(key, item);
    }
}
