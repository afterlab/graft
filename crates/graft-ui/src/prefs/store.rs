//! The user config file (`<config dir>/graft/config.toml`) as Preferences writes it: read, change one
//! key, write back atomically, keeping every other table, key, comment and the file's layout. And what
//! overrides it: a variable in the environment or the development layer replaces a user setting at the
//! next start.

use graft_core::config::Layers;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use toml_edit::{DocumentMut, Item};

pub fn user_file() -> Option<PathBuf> {
    Layers::discover(&std::env::current_dir().unwrap_or_default()).user_file
}

/// Reads the file (missing: empty), applies `change`, writes it back (temp file, then rename).
pub fn update(file: &Path, change: impl FnOnce(&mut DocumentMut)) -> Result<(), String> {
    let mut doc: DocumentMut = match std::fs::read_to_string(file) {
        Ok(text) => text.parse().map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => DocumentMut::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    change(&mut doc);
    graft_types::fs_util::write_atomic(file, doc.to_string().as_bytes()).map_err(|e| format!("{}: {e}", file.display()))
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

/// Sets `[table] key` to a path, or removes the key for `None`; a table left empty is dropped.
pub fn set_path(doc: &mut DocumentMut, table: &str, key: &str, path: Option<&Path>) {
    match path {
        Some(p) => set(doc, table, key, toml_edit::value(p.to_string_lossy().into_owned())),
        None => unset(doc, table, key),
    }
}

/// Removes `[table] key`; a table left empty is dropped.
pub fn unset(doc: &mut DocumentMut, table: &str, key: &str) {
    let emptied = doc.get_mut(table).and_then(Item::as_table_like_mut).is_some_and(|t| {
        t.remove(key);
        t.is_empty()
    });
    if emptied {
        doc.remove(table);
    }
}

/// Adds a folder to the end of `[models] roots`.
pub fn add_root(doc: &mut DocumentMut, root: &graft_registry::ModelRoot) {
    let listed = doc.to_string().parse::<toml::Table>().ok();
    let mut roots = listed.and_then(|t| t.get("models")?.get("roots")?.as_array().cloned()).unwrap_or_default();
    roots.extend(toml::Value::try_from(root));
    if let Some(item) = item(&toml::Value::Array(roots)) {
        set(doc, "models", "roots", item);
    }
}

/// A value serialized by `toml` (a model folder list) as an item of the document.
pub fn item(value: &toml::Value) -> Option<Item> {
    value.to_string().parse::<toml_edit::Value>().ok().map(Item::Value)
}

/// The settings something else can replace: the id of the row, the variable, the key in the config.
const REPLACEABLE: [(&str, Option<&str>, &[&str]); 23] = [
    ("data-folder", Some("GRAFT_DATA_DIR"), &["data_dir"]),
    ("outputs-folder", Some("GRAFT_OUTPUT_DIR"), &["outputs_dir"]),
    ("model-folders", Some("GRAFT_MODEL_DIRS"), &["models", "roots"]),
    ("download-folder", None, &["models", "download_dir"]),
    ("attention", None, &["workers", "attention"]),
    ("compile", None, &["workers", "compile"]),
    ("memory_mode", None, &["workers", "memory_mode"]),
    ("memory-models", None, &["workers", "ram_budget_mb"]),
    ("memory-free", None, &["cache", "memory_keep_free_mb"]),
    ("memory-results", None, &["cache", "memory_mb"]),
    ("memory-card", None, &["cache", "memory_vram_mb"]),
    ("preview-method", None, &["preview", "method"]),
    ("preview-interval", None, &["preview", "interval_ms"]),
    ("preview-size", None, &["preview", "size"]),
    ("ffmpeg", None, &["media", "ffmpeg"]),
    ("ffprobe", None, &["media", "ffprobe"]),
    ("agents-allow", None, &["agents", "allow_attach"]),
    ("install_plugin", None, &["approvals", "install_plugin"]),
    ("download", None, &["approvals", "download"]),
    ("sync_environment", None, &["approvals", "sync_environment"]),
    ("agent_actions", None, &["approvals", "agent_actions"]),
    ("hf-mirror", Some("HF_ENDPOINT"), &[]),
    ("pypi-mirror", Some("UV_DEFAULT_INDEX"), &[]),
];

/// Why a setting saved here may not be the one used: the environment variable or the development config that
/// replaces it, by the id of its row. Read once when Preferences opens (drawing reads no file).
pub fn overrides(layers: &Layers) -> HashMap<&'static str, String> {
    let dev = layers.dev_file.as_ref().and_then(|file| Some((file, std::fs::read_to_string(file).ok()?.parse::<toml::Table>().ok()?)));
    let why = |var: Option<&str>, key: &[&str]| {
        if let Some(var) = var.filter(|v| std::env::var_os(v).is_some_and(|x| !x.is_empty())) {
            return Some(match var.starts_with("GRAFT_") {
                true => format!("The environment variable {var} sets this and replaces it at the next start."),
                false => format!("Python uses the environment variable {var} instead."),
            });
        }
        let (file, table) = dev.as_ref()?;
        let (first, rest) = key.split_first()?;
        rest.iter().try_fold(table.get(*first)?, |value, key| value.get(key))?;
        Some(format!("The development config {} sets this and replaces it at the next start.", file.display()))
    };
    REPLACEABLE.into_iter().filter_map(|(row, var, key)| Some((row, why(var, key)?))).collect()
}
