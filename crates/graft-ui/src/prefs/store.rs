//! The user config file (`<config dir>/graft/config.toml`) as Preferences writes it: read, change one
//! table, write back atomically, keeping every other table and key. And what overrides it: a variable in
//! the environment or the development layer replaces a user setting at the next start.

use std::path::{Path, PathBuf};

pub fn user_file() -> Option<PathBuf> {
    graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default()).user_file
}

/// Reads the file (missing: empty), applies `change`, writes it back (temp file, then rename).
pub fn update(file: &Path, change: impl FnOnce(&mut toml::Table)) -> Result<(), String> {
    let mut doc: toml::Table = match std::fs::read_to_string(file) {
        Ok(text) => text.parse().map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    change(&mut doc);
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let tmp = file.with_extension("toml.tmp");
    std::fs::write(&tmp, doc.to_string()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, file).map_err(|e| format!("{}: {e}", file.display()))
}

/// The table `name` of `doc`, created when missing (a non-table value of that name is replaced).
pub fn table<'a>(doc: &'a mut toml::Table, name: &str) -> &'a mut toml::Table {
    if !matches!(doc.get(name), Some(toml::Value::Table(_))) {
        doc.insert(name.to_owned(), toml::Value::Table(toml::Table::new()));
    }
    match doc.get_mut(name) {
        Some(toml::Value::Table(t)) => t,
        _ => unreachable!("inserted above"),
    }
}

/// Sets `[table] key` to a path, or removes the key for `None`; an empty table is dropped.
pub fn set_path(doc: &mut toml::Table, table_name: &str, key: &str, path: Option<&Path>) {
    let t = table(doc, table_name);
    match path {
        Some(p) => {
            t.insert(key.to_owned(), toml::Value::String(p.to_string_lossy().into_owned()));
        }
        None => {
            t.remove(key);
        }
    }
    if t.is_empty() {
        doc.remove(table_name);
    }
}

/// Why a setting saved here may not be the one used at the next start: the environment variable or the
/// development config that replaces it (`None`: nothing does).
pub fn overridden(env: Option<&str>, dev_key: &[&str]) -> Option<String> {
    if let Some(var) = env.filter(|v| graft_types::legacy::env_var_os(v).is_some_and(|x| !x.is_empty())) {
        return Some(format!("{var} is set in the environment and replaces this setting at the next start."));
    }
    let layers = graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default());
    let dev = layers.dev_file?;
    let text = std::fs::read_to_string(&dev).ok()?;
    let parsed = text.parse::<toml::Value>().ok()?;
    let mut value = &parsed;
    for key in dev_key {
        value = value.get(key)?;
    }
    Some(format!("The development config {} sets this and replaces it at the next start.", dev.display()))
}
