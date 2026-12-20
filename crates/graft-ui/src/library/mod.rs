//! Node favourites and recents (lane UIQ): the node types the user starred in the Add Node palette and
//! the ones added last, kept between sessions in `node-library.json` in the data folder. The palette
//! lists them first (`canvas::palette`).
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use gpui_kit::*;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use crate::editor::Entry;
use crate::mounts::Section;
use graft_types::{NodeTypeRef, fs_util::write_atomic};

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
    if let Err(e) = store(path, state) {
        tracing::warn!("could not save the node favourites: {e}");
    }
}

/// Replaces the file as a whole: a disk that is full leaves the old list, not half a file.
fn store(path: &Path, state: &State) -> std::io::Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(state)?)
}

/// The id a saved node type has in `entries` now: an update may have renamed the node (its old id is one of
/// its `aliases`) or brought a newer minor version. `None` when the node is not installed.
fn id_now(saved: &str, entries: &[Entry]) -> Option<String> {
    let NodeTypeRef::Plugin {
        plugin,
        version,
        name,
    } = saved.parse().ok()?
    else {
        return None;
    };
    let called = |by_alias: bool| {
        entries.iter().find(|e| {
            matches!(&e.ty, NodeTypeRef::Plugin { plugin: p, version: v, name: n }
                if *p == plugin && v.major == version.major
                    && if by_alias { e.spec.aliases.contains(&name) } else { *n == name })
        })
    };
    called(false)
        .or_else(|| called(true))
        .map(|e| e.ty.to_string())
}

/// Gives the starred and recent nodes the ids they have in the catalog now; one that is not installed stays.
pub(crate) fn follow(entries: &[Entry]) {
    with(|s| {
        for list in [&mut s.favourites, &mut s.recents] {
            let mut seen = std::collections::HashSet::new();
            for id in list.iter_mut() {
                if let Some(now) = id_now(id, entries) {
                    *id = now;
                }
            }
            list.retain(|id| seen.insert(id.clone()));
        }
    })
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

#[cfg(test)]
mod tests {
    // Not `super::*`: gpui's own `test` attribute would come with it.
    use super::{Entry, State, id_now, store};
    use std::sync::Arc;

    fn entry(version: &str, id: &str, aliases: &[&str]) -> Entry {
        Entry {
            ty: format!("graft.core@{version}/{id}").parse().unwrap(),
            spec: Arc::new(
                serde_json::from_value(serde_json::json!({
                    "id": id, "version": version, "title": id, "category": "image",
                    "implementations": [], "aliases": aliases,
                }))
                .unwrap(),
            ),
        }
    }

    #[test]
    fn a_starred_node_is_found_after_an_update_renamed_it() {
        let entries = [
            entry("1.0", "Blur", &[]),
            entry("1.2", "Vignette", &["ImageVignette"]),
        ];
        let now = |id| id_now(id, &entries);
        assert_eq!(now("graft.core@1.0/Blur").unwrap(), "graft.core@1.0/Blur");
        // A newer minor version, then another id.
        let vignette = "graft.core@1.2/Vignette";
        assert_eq!(now("graft.core@1.0/Vignette").unwrap(), vignette);
        assert_eq!(now("graft.core@1.0/ImageVignette").unwrap(), vignette);
        // Another major version, another plugin and a node that is gone are other nodes.
        assert_eq!(now("graft.core@2.0/Blur"), None);
        assert_eq!(now("graft.other@1.0/Blur"), None);
        assert_eq!(now("graft.core@1.0/Gone"), None);
    }

    /// Writing over the file itself would empty it first: with no space left the list is then lost.
    #[test]
    fn the_favourites_are_replaced_as_a_whole() {
        let dir = std::env::temp_dir().join(format!("graft-library-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, old) = (dir.join("node-library.json"), dir.join("old"));
        std::fs::write(&path, "old").unwrap();
        std::fs::hard_link(&path, &old).unwrap();
        store(&path, &State::default()).unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "old");
        assert!(std::fs::read_to_string(&path).unwrap().contains("recents"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
