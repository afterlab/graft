//! The user's keymap: changes to the default shortcuts (`actions::SHORTCUTS`), kept in `keymap.json`
//! next to the user config file. A row is named by its context and default keys, so a change survives
//! a reordered table. The keymap is read when Graft starts; a change binds at once (`actions::rebind`).

use crate::actions::{SHORTCUTS, Shortcut, ctx};
use gpui_kit::Keystroke;
use std::{collections::BTreeMap, path::PathBuf, sync::RwLock};

static OVERRIDES: RwLock<BTreeMap<String, String>> = RwLock::new(BTreeMap::new());

const VERSION: u32 = 1;

/// Rows whose default keys changed after users could change them: the names the keymap file knows them by. Keys
/// chosen for "Next workflow" must not become those of the switcher, which has its old default.
const NAMES: [(&str, &str); 4] = [
    ("Next workflow", "ctrl-tab"),
    ("Previous workflow", "ctrl-shift-tab"),
    ("Switch workflow, last used first", "switch-workflow"),
    ("Switch workflow, backwards", "switch-workflow-back"),
];

/// The stable name of a default row: its default keys, or its label when it has none.
pub fn id(s: &Shortcut) -> String {
    let named = NAMES.iter().find(|(label, _)| *label == s.label);
    let name = match named {
        Some((_, name)) => name,
        None if s.keys.is_empty() => s.label,
        None => s.keys,
    };
    format!("{}|{name}", s.context.unwrap_or(""))
}

pub fn file() -> Option<PathBuf> {
    super::store::user_file().map(|f| f.with_file_name("keymap.json"))
}

/// The keys a row is bound to now: the user's change, else the default. Empty: unbound.
pub fn effective(s: &Shortcut) -> String {
    OVERRIDES
        .read()
        .ok()
        .and_then(|o| o.get(&id(s)).cloned())
        .unwrap_or_else(|| s.keys.to_owned())
}

pub fn is_changed(s: &Shortcut) -> bool {
    OVERRIDES.read().is_ok_and(|o| o.contains_key(&id(s)))
}

pub fn any_changed() -> bool {
    OVERRIDES.read().is_ok_and(|o| !o.is_empty())
}

/// Reads `keymap.json` (at start). A missing or unreadable file leaves the defaults.
pub fn load() {
    if let Some(text) = file().and_then(|f| std::fs::read_to_string(f).ok())
        && let Ok(map) = parse(&text) {
            *OVERRIDES.write().unwrap() = map;
        }
}

fn parse(text: &str) -> Result<BTreeMap<String, String>, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let bindings = v
        .get("bindings")
        .and_then(|b| b.as_object())
        .ok_or("not a Graft keymap file (no \"bindings\")")?;
    let known: Vec<String> = SHORTCUTS.iter().map(id).collect();
    Ok(bindings
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
        .filter(|(k, keys)| known.contains(k) && (keys.is_empty() || valid(keys)))
        .collect())
}

fn save() -> Result<(), String> {
    let file = file().ok_or("This system names no config folder.")?;
    write_to(&file)
}

fn write_to(file: &std::path::Path) -> Result<(), String> {
    let bindings = OVERRIDES.read().map_err(|e| e.to_string())?.clone();
    let text = serde_json::to_string_pretty(
        &serde_json::json!({ "graft_keymap": VERSION, "bindings": bindings }),
    )
    .map_err(|e| e.to_string())?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    graft_types::fs_util::write_atomic(file, text.as_bytes())
        .map_err(|e| format!("{}: {e}", file.display()))
}

/// Binds `s` to `keys` (empty: unbound); the default keys remove the change. Saved at once.
pub fn set(s: &Shortcut, keys: &str) -> Result<(), String> {
    set_in_memory(s, keys);
    save()
}

/// [`set`] without saving (tests).
pub(crate) fn set_in_memory(s: &Shortcut, keys: &str) {
    if let Ok(mut o) = OVERRIDES.write() {
        if keys == s.keys {
            o.remove(&id(s));
        } else {
            o.insert(id(s), keys.to_owned());
        }
    }
}

pub fn reset_all() -> Result<(), String> {
    OVERRIDES.write().map_err(|e| e.to_string())?.clear();
    save()
}

pub fn export(to: &std::path::Path) -> Result<(), String> {
    write_to(to)
}

/// Replaces the keymap with a file's; returns how many rows it changes.
pub fn import(from: &std::path::Path) -> Result<usize, String> {
    let text = std::fs::read_to_string(from).map_err(|e| format!("{}: {e}", from.display()))?;
    let map = parse(&text)?;
    let n = map.len();
    *OVERRIDES.write().map_err(|e| e.to_string())? = map;
    save()?;
    Ok(n)
}

const MODS: [&str; 4] = ["ctrl", "alt", "shift", "cmd"];

/// Splits "secondary-shift-z" or "secondary--" into modifiers and the key.
fn split(keys: &str) -> (Vec<&str>, &str) {
    let (mods, key) = match keys.strip_suffix('-') {
        Some("") => ("", "-"),
        Some(head) => (head.strip_suffix('-').unwrap_or(head), "-"),
        None => keys.rsplit_once('-').unwrap_or(("", keys)),
    };
    (mods.split('-').filter(|m| !m.is_empty()).collect(), key)
}

fn norm_mod(m: &str) -> Option<&'static str> {
    Some(match m {
        "secondary" if cfg!(target_os = "macos") => "cmd",
        "secondary" | "ctrl" | "control" => "ctrl",
        "alt" | "option" => "alt",
        "shift" => "shift",
        "cmd" | "super" | "win" | "platform" => "cmd",
        _ => return None,
    })
}

/// Whether `keys` is one keystroke made of known modifiers and a key.
pub fn valid(keys: &str) -> bool {
    let (mods, key) = split(keys);
    !key.is_empty() && !keys.contains(' ') && mods.iter().all(|m| norm_mod(m).is_some())
}

/// The keystroke in one spelling, to compare two rows ("secondary-z" is "ctrl-z" off macOS).
pub fn canon(keys: &str) -> String {
    let (mods, key) = split(keys);
    let mods: Vec<&str> = mods.iter().filter_map(|m| norm_mod(m)).collect();
    let mut out: Vec<&str> = MODS.into_iter().filter(|m| mods.contains(m)).collect();
    let key = key.to_ascii_lowercase();
    out.push(&key);
    out.join("-")
}

/// A pressed keystroke as a keymap string ("secondary-shift-z"); none for a modifier alone.
pub fn from_keystroke(k: &Keystroke) -> Option<String> {
    let key = k.key.as_str();
    if key.is_empty()
        || matches!(
            key,
            "shift" | "control" | "alt" | "platform" | "function" | "ctrl" | "cmd" | "super"
        )
    {
        return None;
    }
    let m = &k.modifiers;
    let mut parts: Vec<&str> = Vec::new();
    if cfg!(target_os = "macos") {
        if m.platform {
            parts.push("secondary");
        }
        if m.control {
            parts.push("ctrl");
        }
    } else {
        if m.control {
            parts.push("secondary");
        }
        if m.platform {
            parts.push("cmd");
        }
    }
    if m.alt {
        parts.push("alt");
    }
    if m.shift {
        parts.push("shift");
    }
    parts.push(key);
    Some(parts.join("-"))
}

fn overlap(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (None, _) | (_, None) => true,
        (Some(a), Some(b)) => {
            a == b
                || a == ctx::SHELL
                || b == ctx::SHELL
                || (a.starts_with(ctx::CANVAS) && b.starts_with(ctx::CANVAS))
        }
    }
}

/// The labels of other actions on the same keys where both can fire, when row `i` or the other row
/// was changed (the default keymap repeats some keys on purpose).
pub fn conflicts(i: usize) -> Vec<&'static str> {
    let s = &SHORTCUTS[i];
    let keys = effective(s);
    if keys.is_empty() {
        return Vec::new();
    }
    let me = canon(&keys);
    let mut out: Vec<&'static str> = Vec::new();
    for (j, o) in SHORTCUTS.iter().enumerate() {
        let okeys = effective(o);
        if j == i
            || o.label == s.label
            || okeys.is_empty()
            || canon(&okeys) != me
            || !overlap(s.context, o.context)
        {
            continue;
        }
        if (is_changed(s) || is_changed(o)) && !out.contains(&o.label) {
            out.push(o.label);
        }
    }
    out
}
