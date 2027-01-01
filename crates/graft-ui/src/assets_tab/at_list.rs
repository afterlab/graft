//! The "@" list: what is shown while a name is being written, in a prompt and in the chat.
//!
//! [`find`] gives the assets for what is written behind the @: with nothing yet, the last used and then all by name; with
//! letters, the best first; with "mira." the files of @mira. [`Found::items`] makes them rows of the shared list
//! ([`crate::pick_list`]), [`Row::text`] is what a pick writes, [`foot`] is what stays under the rows. The place to write
//! in keeps the keyboard and opens the list itself ([`crate::pick_list::PickList::beside_text`]).
//!
//! The names are read once and again after each change of the library ([`follow`]), so that no key press reads anything.

use gpui_kit::*;
use graft_core::AssetsExt as _;
use graft_core::EngineEvent;
use graft_types::asset_names::{KnownNames, name_key};
use graft_types::{AssetQuery, AssetSort, AssetSummary};
use std::rc::Rc;
use std::sync::Arc;

use super::{picker, words};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::icons::Icon;
use crate::pick_list::{Foot, Item};

/// How many of the last used stand first.
const RECENT: usize = 5;

/// An asset with what is looked for in it.
struct Known {
    asset: Arc<AssetSummary>,
    key: String,
    words: String,
    /// Its row, made when it is first shown.
    row: Shown,
}

/// The row of an asset, made once for all lists.
type Shown = Rc<std::cell::OnceCell<Item>>;

/// The library as the list needs it.
#[derive(Default)]
struct Library {
    /// By name.
    all: Rc<Vec<Known>>,
    /// The last used first: places in `all`.
    recent: Vec<usize>,
    /// What counts as a name of the library.
    names: Rc<KnownNames>,
    /// Goes up with every read.
    serial: u64,
    reading: bool,
    again: bool,
}

impl Global for Library {}

/// Reads the names now and after each change.
pub fn follow(bridge: &Entity<EngineBridge>, cx: &mut App) {
    read(cx);
    cx.subscribe(bridge, |_, e: &BridgeEvent, cx| {
        if matches!(&*e.0, EngineEvent::AssetsChanged { .. }) {
            read(cx);
        }
    })
    .detach();
}

fn read(cx: &mut App) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let lib = cx.default_global::<Library>();
    if std::mem::replace(&mut lib.reading, true) {
        lib.again = true;
        return;
    }
    let query = AssetQuery {
        sort: AssetSort::Used,
        ..AssetQuery::default()
    };
    let answer = crate::rt::spawn(async move { engine.assets().list(query).await });
    super::when(answer, cx, |list, cx| {
        let lib = cx.default_global::<Library>();
        lib.reading = false;
        let again = std::mem::take(&mut lib.again);
        if let Ok(list) = list {
            set(list.assets, cx);
        }
        if again {
            read(cx);
        }
    });
}

/// Takes the assets, the last used first.
pub(crate) fn set(used: Vec<AssetSummary>, cx: &mut App) {
    let known = |a: AssetSummary| {
        let labels = a.files.iter().map(|f| f.label.as_str());
        let words = [words::kind(a.kind), &a.called].into_iter();
        let words = words.chain(a.tags.iter().map(String::as_str)).chain(labels);
        Known {
            key: name_key(&a.name),
            words: words.collect::<Vec<_>>().join(" ").to_lowercase(),
            asset: Arc::new(a),
            row: Shown::default(),
        }
    };
    let used: Vec<Known> = used.into_iter().map(known).collect();
    let last: Vec<String> = (used.iter().filter(|k| k.asset.used.is_some()))
        .map(|k| k.key.clone())
        .take(RECENT)
        .collect();
    let mut all = used;
    all.sort_by(|a, b| a.key.cmp(&b.key));
    let place = |key: &String| all.iter().position(|k| k.key == *key);
    let lib = cx.default_global::<Library>();
    lib.recent = last.iter().filter_map(place).collect();
    let labels = |k: &Known| {
        k.asset
            .files
            .iter()
            .map(|f| f.label.clone())
            .collect::<Vec<_>>()
    };
    lib.names = Rc::new(KnownNames::new(
        all.iter().map(|k| (&k.asset.name, labels(k))),
    ));
    lib.all = Rc::new(all);
    lib.serial += 1;
}

/// Changes with every change of the library.
pub fn serial(cx: &App) -> u64 {
    cx.try_global::<Library>().map_or(0, |l| l.serial)
}

/// Every name of the library.
pub fn all_names(cx: &App) -> Rc<KnownNames> {
    cx.try_global::<Library>()
        .map(|l| l.names.clone())
        .unwrap_or_default()
}

/// Runs `then` when the library has changed.
pub fn on_change<V: 'static>(
    cx: &mut Context<V>,
    then: impl Fn(&mut V, &mut Context<V>) + 'static,
) {
    cx.default_global::<Library>();
    let mut before = serial(cx);
    cx.observe_global::<Library>(move |this, cx| {
        let now = serial(cx);
        if std::mem::replace(&mut before, now) != now {
            then(this, cx);
        }
    })
    .detach();
}

/// The asset called `name`, as the library has it now.
pub fn named(name: &str, cx: &App) -> Option<Arc<AssetSummary>> {
    let all = &cx.try_global::<Library>()?.all;
    let key = name_key(name);
    let at = all.binary_search_by(|k| k.key.as_str().cmp(&key)).ok()?;
    Some(all[at].asset.clone())
}

/// One row: an asset, or one of its files.
#[derive(Clone)]
pub struct Row {
    pub asset: Arc<AssetSummary>,
    pub file: Option<usize>,
    shown: Shown,
}

impl Row {
    /// What is written into the text: "@mira" or "@mira.face".
    pub fn text(&self) -> String {
        match self.file.and_then(|f| self.asset.files.get(f)) {
            Some(file) => format!("@{}.{}", self.asset.name, file.label),
            None => format!("@{}", self.asset.name),
        }
    }
}

/// What the list shows for a text behind the @.
#[derive(Clone, Default)]
pub struct Found {
    pub rows: Vec<Row>,
    /// How many of the first rows are the last used; the others are all by name. 0 for a search.
    pub recent: usize,
    query: String,
    /// The rows are the files of this asset.
    of: Option<String>,
}

/// The assets for what is written behind the @.
pub fn find(query: &str, cx: &App) -> Found {
    let Some(lib) = cx.try_global::<Library>() else {
        return Found::default();
    };
    let asset = |at: usize| Row {
        asset: lib.all[at].asset.clone(),
        file: None,
        shown: lib.all[at].row.clone(),
    };
    let of = |rows, recent, of| Found {
        rows,
        recent,
        query: query.to_owned(),
        of,
    };
    if query.is_empty() {
        // A short list needs no second order.
        let recent = match lib.all.len() > RECENT {
            true => lib.recent.as_slice(),
            false => &[],
        };
        let all = recent.iter().copied().chain(0..lib.all.len());
        return of(all.map(asset).collect(), recent.len(), None);
    }
    if let Some((name, label)) = query.split_once('.') {
        let Some(asset) = named(name, cx) else {
            return of(Vec::new(), 0, None);
        };
        let label = name_key(label);
        let mut files: Vec<(bool, usize)> = (asset.files.iter().enumerate())
            .filter_map(|(i, f)| {
                let at = name_key(&f.label).find(&label)?;
                Some((at > 0, i))
            })
            .collect();
        files.sort();
        let row = |(_, i)| Row {
            asset: asset.clone(),
            file: Some(i),
            shown: Shown::default(),
        };
        let name = asset.name.clone();
        return of(files.into_iter().map(row).collect(), 0, Some(name));
    }
    let key = name_key(query);
    let mut hits: Vec<(u8, usize)> = (lib.all.iter().enumerate())
        .filter_map(|(at, k)| Some((rank(k, &key)?, at)))
        .collect();
    hits.sort();
    of(hits.into_iter().map(|(_, at)| asset(at)).collect(), 0, None)
}

/// How well an asset answers: its whole name, its beginning, a part of it that begins so, letters inside, its type, tags
/// and files.
fn rank(k: &Known, key: &str) -> Option<u8> {
    match k.key.find(key) {
        Some(0) if k.key.len() == key.len() => Some(0),
        Some(0) => Some(1),
        Some(_)
            if k.key
                .match_indices(key)
                .any(|(i, _)| k.key[..i].ends_with('_')) =>
        {
            Some(2)
        }
        Some(_) => Some(3),
        // One letter is in nearly every tag.
        None => (key.chars().nth(1).is_some() && k.words.contains(key)).then_some(4),
    }
}

impl Found {
    /// The name is written in full and there is nothing else to choose: no list is needed.
    pub fn done(&self) -> bool {
        let [one] = self.rows.as_slice() else {
            return false;
        };
        let written = match one.file {
            Some(f) => format!("{}.{}", one.asset.name, one.asset.files[f].label),
            None => one.asset.name.clone(),
        };
        name_key(&written) == name_key(&self.query)
    }

    /// Whether the files of one asset are shown and no letter of a label is written: "@mira." may be the end of a
    /// sentence, so nothing is highlighted yet.
    pub fn may_end_here(&self) -> bool {
        self.of.is_some() && self.query.ends_with('.')
    }

    /// The same rows in the same order.
    pub fn same(&self, other: &Self) -> bool {
        let ids = |f: &Self| f.rows.len() == other.rows.len() && f.recent == other.recent;
        ids(self)
            && (self.rows.iter().zip(&other.rows))
                .all(|(a, b)| a.file == b.file && Arc::ptr_eq(&a.asset, &b.asset))
    }

    /// The line over the rows: "2 assets for “r”".
    pub fn note(&self) -> String {
        match (&self.of, self.query.is_empty()) {
            (Some(name), _) => format!("Files of @{name}"),
            (None, true) => words::assets(self.rows.len() - self.recent),
            (None, false) => format!("{} for “{}”", words::assets(self.rows.len()), self.query),
        }
    }

    /// The rows for the shared list, under "Recent" and "All".
    pub fn items(&self) -> Vec<Item> {
        let row = |(at, row): (usize, &Row)| match row.file {
            Some(f) => picker::file_item(&row.asset, f),
            None => {
                let make = || {
                    let item = picker::item(&row.asset);
                    match row.asset.files.len() {
                        0 | 1 => item,
                        _ => item.more("files"),
                    }
                };
                let item = row.shown.get_or_init(make).clone();
                match self.recent {
                    0 => item,
                    n if at < n => item.group("Recent"),
                    _ => item.group("All"),
                }
            }
        };
        self.rows.iter().enumerate().map(row).collect()
    }
}

/// What stays under the rows: the tab, and a new asset, called `typed` to begin with. `write` gets its name after a Save.
pub fn foot(typed: &str, write: impl Fn(&str, &mut Window, &mut App) + 'static) -> Vec<Foot> {
    let write = Rc::new(write);
    let typed = typed.to_owned();
    vec![
        Foot::new(Icon::Bookmark, "Open Assets", |window, cx| {
            window.dispatch_action(Box::new(crate::actions::ShowAssets), cx)
        }),
        Foot::new(Icon::Plus, "Add asset…", move |window, cx| {
            let write = write.clone();
            let start = super::dialog::Start {
                name: typed.clone(),
                ..super::dialog::Start::default()
            };
            super::dialog::add(start, window, cx, move |changes, window, cx| {
                if let Some(new) = changes.first() {
                    write(&new.asset.name, window, cx);
                }
            })
        }),
    ]
}

/// What the list says without any asset.
pub const EMPTY: &str = "There is no asset yet";

#[cfg(test)]
#[path = "at_list_tests.rs"]
mod tests;
