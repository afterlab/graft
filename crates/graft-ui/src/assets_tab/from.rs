//! Where files that are not yet assets meet the library: "Save as Asset…" and "Add to Asset" on anything that shows a
//! result (a thumbnail, the viewer, a node, the queue, the chat), and "From Assets…" in a file field.
//!
//! A result may be a temporary preview. It is held from the moment the row is pressed until the dialog is gone, so no
//! clean-up takes it before the library has its copy.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui_kit::base::ElementExt as _;
use gpui_kit::{
    App, Div, InteractiveElement as _, MouseButton, Pixels, Point, SharedString, Stateful, Window,
};
use graft_types::asset_names::free_name;
use graft_types::{AssetId, AssetQuery, AssetSort, FileKind, FileState};

use super::{after, dialog, guess, picker};
use crate::icons::Icon;
use crate::pages::PageKind;
use crate::popup::{self, Item};

/// The name under which the files of an open dialog are held.
pub(crate) const HOLD: &str = "asset-dialog";

/// How many assets "Add to Asset" names before "Choose…".
const LATEST: usize = 5;

/// What kind of asset file this is, by its name: only for the word of a name that is offered.
fn kind_of(path: &Path) -> FileKind {
    match crate::media::kind_for(crate::media::mime_for_file(path), &serde_json::Value::Null) {
        crate::media::MediaKind::Image => FileKind::Picture,
        crate::media::MediaKind::Video => FileKind::Video,
        crate::media::MediaKind::Audio => FileKind::Sound,
        crate::media::MediaKind::Text => FileKind::Text,
        _ => FileKind::Other,
    }
}

/// The prompt a result was made with, from what the file says of itself.
fn prompt_of(records: Option<&graft_engine::Records>, path: &Path) -> Option<String> {
    let inside = || crate::viewer::png_meta::read_png_meta(path).ok()?.manifest;
    let found = graft_engine::records::details_at_hand(records, path, inside)?;
    let made: graft_engine::RunManifest = serde_json::from_str(&found.text).ok()?;
    crate::viewer::manifest_diff::prompt(&made.graph)
}

/// The files that are there, held. None and a sentence when none is.
fn held(files: Vec<PathBuf>, cx: &mut App) -> Option<Vec<PathBuf>> {
    let there: Vec<PathBuf> = files.iter().filter(|f| f.is_file()).cloned().collect();
    if there.is_empty() {
        let name = files.first().and_then(|f| f.file_name());
        let name = name
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        after::failed(format!("{name}: {}", graft_core::NO_LONGER_KEPT), cx);
        return None;
    }
    if let Some(engine) = super::engine(cx) {
        engine.hold_files(HOLD, &there);
    }
    Some(there)
}

/// "Save as Asset…": the dialog with these files, the first one's prompt on offer and a free name.
pub fn save(files: Vec<PathBuf>, window: &mut Window, cx: &mut App) {
    save_then(files, window, cx, |_, _| {});
}

/// The same; `then` gets the new asset.
pub fn save_then(
    files: Vec<PathBuf>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(AssetId, &mut App) + 'static,
) {
    let Some(files) = held(files, cx) else {
        return;
    };
    let names: Vec<(String, FileKind)> = files
        .iter()
        .map(|f| {
            let name = f.file_name().map(|n| n.to_string_lossy().into_owned());
            (name.unwrap_or_default(), kind_of(f))
        })
        .collect();
    // Names a program gave say nothing: a word for what it is, with the next free number. A temporary preview's name is
    // always such a one.
    let temporary = super::engine(cx).is_some_and(|e| {
        files
            .iter()
            .all(|f| f.starts_with(&e.runtime().config.temp_dir))
    });
    let name = match (
        // "s7.wav" would give "s", which says as little.
        temporary || guess::guess(&names, &[]).name.len() < 3,
        super::engine(cx),
    ) {
        (true, Some(engine)) => {
            let word = match names.first().map(|n| n.1) {
                Some(FileKind::Picture) => "picture",
                Some(FileKind::Video) => "video",
                Some(FileKind::Sound) => "sound",
                Some(FileKind::Text) => "text",
                _ => "file",
            };
            free_name(word, |key| engine.asset_library().find(key).is_some())
        }
        _ => String::new(),
    };
    let records = super::engine(cx).map(|e| e.records().clone());
    let start = dialog::Start {
        offer: files.first().and_then(|f| prompt_of(records.as_deref(), f)),
        files,
        must_copy: true,
        name,
        made_by: None,
        results: true,
    };
    dialog::add(start, window, cx, move |changes, _, cx| {
        after::added(changes, cx);
        if let Some(new) = changes.first() {
            then(new.asset.id.clone(), cx);
        }
    });
}

/// "Add to Asset": that asset's Edit dialog with these files added.
pub fn add_to(id: AssetId, files: Vec<PathBuf>, window: &mut Window, cx: &mut App) {
    let Some(files) = held(files, cx) else {
        return;
    };
    dialog::add_files_to(id, files, true, window, cx, |changes, _, cx| {
        after::edited(changes, cx)
    });
}

/// The same, to an asset that is chosen first.
pub fn add_to_chosen(files: Vec<PathBuf>, window: &mut Window, cx: &mut App) {
    let Some(files) = held(files, cx) else {
        return;
    };
    picker::choose("Add to Asset", None, window, cx, move |id, window, cx| {
        add_to(id, files.clone(), window, cx)
    });
}

/// The assets used last, newest first.
pub fn latest(cx: &App) -> Vec<(AssetId, String)> {
    let Some(engine) = super::engine(cx) else {
        return Vec::new();
    };
    let query = AssetQuery {
        sort: AssetSort::Used,
        limit: Some(LATEST),
        ..Default::default()
    };
    let list = engine.asset_library().list(&query).ok();
    let assets = list.map(|l| l.assets).unwrap_or_default();
    assets.into_iter().map(|a| (a.id, a.name)).collect()
}

/// How "Save as Asset…" reads for this many files.
pub fn save_label(files: usize) -> SharedString {
    match files {
        0 | 1 => "Save as Asset…".into(),
        n => format!("Save {n} as Assets…").into(),
    }
}

/// The two rows of a menu about these results.
pub fn menu(files: Vec<PathBuf>, cx: &App) -> Vec<Item> {
    let save_files = files.clone();
    let mut to: Vec<Item> = latest(cx)
        .into_iter()
        .map(|(id, name)| {
            let files = files.clone();
            Item::new(format!("@{name}"), move |window, cx| {
                add_to(id.clone(), files.clone(), window, cx)
            })
        })
        .collect();
    if !to.is_empty() {
        to.push(Item::separator());
        let files = files.clone();
        to.push(Item::new("Choose…", move |window, cx| {
            add_to_chosen(files.clone(), window, cx)
        }));
    }
    vec![
        Item::new(save_label(files.len()), move |window, cx| {
            save(save_files.clone(), window, cx)
        })
        .icon(PageKind::Assets.icon()),
        Item::submenu("Add to Asset", to).icon(Icon::Plus),
    ]
}

/// Gives anything that shows a result the two rows: on a right click, and on the Menu key or Shift+F10 while it has the
/// keyboard.
pub fn offer(shows: Stateful<Div>, files: Vec<PathBuf>) -> Stateful<Div> {
    let at: Rc<Cell<Point<Pixels>>> = Rc::default();
    let (seen, pressed, keyed) = (at.clone(), files.clone(), files);
    shows
        .on_prepaint(move |bounds, _, _| seen.set(bounds.bottom_left()))
        .on_mouse_down(MouseButton::Right, move |e, window, cx| {
            cx.stop_propagation();
            popup::open(menu(pressed.clone(), cx), e.position, window, cx);
        })
        .on_key_down(move |e, window, cx| {
            let key = e.keystroke.key.as_str();
            if key == "menu" || (key == "f10" && e.keystroke.modifiers.shift) {
                cx.stop_propagation();
                popup::open(menu(keyed.clone(), cx), at.get(), window, cx);
            }
        })
}

/// What the field takes of an asset, in the words of the picker.
fn a_kind(holds: Option<FileKind>) -> &'static str {
    match holds {
        Some(FileKind::Picture) => "a Picture",
        Some(FileKind::Video) => "a Video",
        Some(FileKind::Sound) => "a Sound",
        Some(FileKind::Text) => "a Text",
        _ => "a File",
    }
}

fn takes(extensions: &[String], path: &Path) -> bool {
    let ending = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    extensions.is_empty()
        || ending.is_some_and(|e| {
            extensions
                .iter()
                .any(|x| x.trim_start_matches('.').eq_ignore_ascii_case(&e))
        })
}

pub(crate) type Chosen = Rc<dyn Fn(PathBuf, &mut Window, &mut App)>;

/// "From Assets…" of a file field: an asset with such a file, then that file's path, as a file dialog would give it.
/// An asset with several asks which one.
pub fn choose_file(
    holds: Option<FileKind>,
    extensions: Vec<String>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(PathBuf, &mut Window, &mut App) + 'static,
) {
    let at = window.mouse_position();
    let then: Chosen = Rc::new(then);
    let note =
        "The field takes the file as it is now. To follow later versions, use the Asset node.";
    let title = format!("From Assets: {}", a_kind(holds));
    picker::choose_noted(title, note, holds, window, cx, move |id, window, cx| {
        take(id, holds, &extensions, at, then.clone(), window, cx)
    });
}

/// The file of asset `id` that a field takes; one with several asks which.
pub(crate) fn take(
    id: AssetId,
    holds: Option<FileKind>,
    extensions: &[String],
    at: Point<Pixels>,
    then: Chosen,
    window: &mut Window,
    cx: &mut App,
) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let Some(asset) = engine.asset_library().get(&id) else {
        return after::failed("It is not in the library any more", cx);
    };
    let files = asset.now().map(|v| v.files.clone()).unwrap_or_default();
    let fit: Vec<(String, PathBuf)> = files
        .iter()
        .filter(|f| holds.is_none_or(|k| f.kind == k))
        .filter_map(|f| match engine.asset_library().file_state(f) {
            FileState::Ready { path } => Some((f.label.clone(), path)),
            _ => None,
        })
        .filter(|(_, path)| takes(extensions, path))
        .collect();
    match fit.as_slice() {
        [] => after::failed(
            format!(
                "@{} has no file this field takes, or it is gone.",
                asset.name
            ),
            cx,
        ),
        [(_, path)] => then(path.clone(), window, cx),
        _ => {
            let rows = fit.into_iter().map(|(label, path)| {
                let then = then.clone();
                Item::new(format!("@{}.{label}", asset.name), move |window, cx| {
                    then(path.clone(), window, cx)
                })
            });
            popup::open(rows.collect(), at, window, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_asset_gets_the_prompt_of_the_output_it_is_made_from() {
        let t = crate::viewer::made_up::Made::new("asset-prompt");
        let prompt = || super::prompt_of(Some(&t.records), &t.film);
        assert_eq!(prompt(), None);
        t.beside();
        assert_eq!(prompt().as_deref(), Some("a red kettle"));
        t.only_kept();
        assert_eq!(prompt().as_deref(), Some("a red kettle"));
    }
}
