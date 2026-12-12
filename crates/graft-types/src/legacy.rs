//! Names from before the product was renamed. They are read, never written: old graph documents,
//! clipboard fragments, PNG metadata keys and `LEAXER_*` environment variables keep working.
//! This is the one place in the Rust tree that spells the old name (see `python/graft-sdk/src/graft/legacy.py`).

use serde_json::Value;
use std::{ffi::OsString, path::PathBuf};

/// The old product name, lower case: the prefix of old plugin ids (`<old>.core`), format tags and PNG keys.
pub const OLD: &str = "leaxer";
const OLD_ENV_PREFIX: &str = "LEAXER_";
const NEW_ENV_PREFIX: &str = "GRAFT_";
/// The old file extension of graph documents.
pub const OLD_DOC_SUFFIX: &str = ".leaxer.json";
/// The old suffix of the run-manifest file next to an output.
pub const OLD_SIDECAR_SUFFIX: &str = ".leaxer-manifest.json";
/// The old name of the document inside a workflow bundle.
pub const OLD_BUNDLE_DOC: &str = "workflow.leaxer.json";

/// `graft.core` for `<old>.core`: the current name of an old dotted id, or `None` when it is not an old one.
pub fn new_dotted(old: &str) -> Option<String> {
    old.strip_prefix(OLD).filter(|rest| rest.starts_with('.')).map(|rest| format!("graft{rest}"))
}

/// The old name of a PNG key or format tag (`graft.graph` -> the old key), to look for in old files.
pub fn old_dotted(new: &str) -> Option<String> {
    new.strip_prefix("graft").filter(|rest| rest.starts_with('.')).map(|rest| format!("{OLD}{rest}"))
}

/// Rewrites the old ids of a parsed graph document or fragment in place: the `format` tag, every node
/// `type` (`<old>.core@1.0/Name`) and the plugin names under `requires.plugins`.
pub fn upgrade_document(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for key in ["format", "type"] {
                if let Some(Value::String(s)) = map.get_mut(key) {
                    if let Some(new) = new_dotted(s) {
                        *s = new;
                    }
                }
            }
            if let Some(Value::Object(plugins)) = map.get_mut("requires").and_then(|r| r.get_mut("plugins")) {
                let old: Vec<String> = plugins.keys().filter(|k| new_dotted(k).is_some()).cloned().collect();
                for k in old {
                    if let (Some(v), Some(new)) = (plugins.remove(&k), new_dotted(&k)) {
                        plugins.insert(new, v);
                    }
                }
            }
            for v in map.values_mut() {
                upgrade_document(v);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(upgrade_document),
        _ => {}
    }
}

/// The old name of an environment variable (`GRAFT_X` -> the `LEAXER_X` of before the rename).
pub fn old_env_name(name: &str) -> Option<String> {
    name.strip_prefix(NEW_ENV_PREFIX).map(|rest| format!("{OLD_ENV_PREFIX}{rest}"))
}

/// `std::env::var_os` that falls back to the old name of a `GRAFT_*` variable.
pub fn env_var_os(name: &str) -> Option<OsString> {
    std::env::var_os(name).or_else(|| old_env_name(name).and_then(|old| std::env::var_os(old)))
}

/// `std::env::var` that falls back to the old name of a `GRAFT_*` variable.
pub fn env_var(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(name).or_else(|e| old_env_name(name).map_or(Err(e), std::env::var))
}

/// The `GRAFT_*` variables of the process (name -> value); old `LEAXER_*` ones count under their new name unless the new one is set.
pub fn env_layer() -> std::collections::BTreeMap<String, OsString> {
    let mut out = std::collections::BTreeMap::new();
    for (k, v) in std::env::vars_os() {
        let Ok(k) = k.into_string() else { continue };
        if let Some(rest) = k.strip_prefix(OLD_ENV_PREFIX) {
            out.entry(format!("{NEW_ENV_PREFIX}{rest}")).or_insert(v);
        } else if k.starts_with(NEW_ENV_PREFIX) {
            out.insert(k, v);
        }
    }
    out
}

/// A per-user folder of the old name next to the new one (`<config>/<old>` beside `<config>/graft`), used
/// only while the new one does not exist yet.
pub fn old_sibling(new_dir: &std::path::Path) -> Option<PathBuf> {
    let old = new_dir.parent()?.join(OLD);
    (!new_dir.exists() && old.exists()).then_some(old)
}
