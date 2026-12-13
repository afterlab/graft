//! The user config file (`<config dir>/graft/config.toml`) as Preferences writes it: read, change one
//! key, write back atomically, keeping every other table, key, comment and the file's layout. And what
//! overrides it: a variable in the environment or the development layer replaces a user setting at the
//! next start.

use std::path::{Path, PathBuf};
use toml_edit::{DocumentMut, Item};

pub fn user_file() -> Option<PathBuf> {
    graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default()).user_file
}

/// Reads the file (missing: empty), applies `change`, writes it back (temp file, then rename).
pub fn update(file: &Path, change: impl FnOnce(&mut DocumentMut)) -> Result<(), String> {
    let mut doc: DocumentMut = match std::fs::read_to_string(file) {
        Ok(text) => text.parse().map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => DocumentMut::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    change(&mut doc);
    write_atomic(file, doc.to_string().as_bytes()).map_err(|e| format!("{}: {e}", file.display()))
}

/// A sibling temporary file renamed over `path`: a crash or a full disk never leaves half a config,
/// which would stop every `graft` command.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp-{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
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
        None => {
            let emptied = doc.get_mut(table).and_then(Item::as_table_like_mut).is_some_and(|t| {
                t.remove(key);
                t.is_empty()
            });
            if emptied {
                doc.remove(table);
            }
        }
    }
}

/// A value serialized by `toml` (a model folder list) as an item of the document.
pub fn item(value: &toml::Value) -> Option<Item> {
    value.to_string().parse::<toml_edit::Value>().ok().map(Item::Value)
}

/// What replaces each setting the pages write, read once when Preferences opens (drawing reads no file).
#[derive(Default)]
pub struct Overrides {
    pub data_dir: Option<String>,
    pub outputs_dir: Option<String>,
    pub model_dirs: Option<String>,
    pub download_dir: Option<String>,
}

impl Overrides {
    pub fn read() -> Self {
        Self {
            data_dir: overridden(Some("GRAFT_DATA_DIR"), &["data_dir"]),
            outputs_dir: overridden(Some("GRAFT_OUTPUT_DIR"), &["outputs_dir"]),
            model_dirs: overridden(Some("GRAFT_MODEL_DIRS"), &["models", "roots"]),
            download_dir: overridden(None, &["models", "download_dir"]),
        }
    }
}

/// Why a setting saved here may not be the one used at the next start: the environment variable or the
/// development config that replaces it (`None`: nothing does).
fn overridden(env: Option<&str>, dev_key: &[&str]) -> Option<String> {
    if let Some(var) = env.filter(|v| std::env::var_os(v).is_some_and(|x| !x.is_empty())) {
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
