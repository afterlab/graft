//! Node favourites and recents (lane UIQ): the node types the user starred in the Add Node palette and
//! the ones added last, kept between sessions in `node-library.json` in the data folder. The palette
//! lists them first (`canvas::palette`).
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use gpui_kit::*;
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

use crate::mounts::Section;

/// How many recently added node types the palette remembers.
const RECENTS_MAX: usize = 8;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct State {
    /// Node type ids, in the order they were starred.
    favourites: Vec<String>,
    /// Node type ids, newest first.
    recents: Vec<String>,
}

static FILE: OnceLock<PathBuf> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);

pub(crate) fn install(_cx: &mut App) {
    let _ = FILE.set(crate::layout_store::resolve_data_dir(None).join("node-library.json"));
}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| {
        FILE.get()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    });
    f(state)
}

fn save(state: &State) {
    let Some(path) = FILE.get() else { return };
    let written = serde_json::to_string_pretty(state)
        .map_err(|e| e.to_string())
        .and_then(|text| std::fs::write(path, text).map_err(|e| e.to_string()));
    if let Err(e) = written {
        tracing::warn!("could not save the node favourites: {e}");
    }
}

/// The starred node type ids.
pub(crate) fn favourites() -> Vec<String> {
    with(|s| s.favourites.clone())
}

/// The recently added node type ids, newest first.
pub(crate) fn recents() -> Vec<String> {
    with(|s| s.recents.clone())
}

pub(crate) fn is_favourite(id: &str) -> bool {
    with(|s| s.favourites.iter().any(|f| f == id))
}

/// Star or unstar a node type; returns whether it is starred now.
pub(crate) fn toggle_favourite(id: &str) -> bool {
    with(|s| {
        let now = match s.favourites.iter().position(|f| f == id) {
            Some(at) => {
                s.favourites.remove(at);
                false
            }
            None => {
                s.favourites.push(id.to_owned());
                true
            }
        };
        save(s);
        now
    })
}

/// A node type was added from the palette.
pub(crate) fn note_used(id: &str) {
    with(|s| {
        s.recents.retain(|r| r != id);
        s.recents.insert(0, id.to_owned());
        s.recents.truncate(RECENTS_MAX);
        save(s);
    })
}
