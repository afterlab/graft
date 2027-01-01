//! What the window says after a change of the library, each with its way back: "Saved as version 4. 2 open workflows use
//! version 3." with Update Them and Undo, "Deleted @mira." with Undo. And the question before assets go that workflows use.

use gpui_kit::{App, Global, Window};
use graft_core::AssetsExt as _;
use graft_types::{Asset, AssetChange, AssetId, AssetUndo, AssetUse};

use super::words;
use crate::bridge::Severity;
use crate::canvas::AssetUser;
use crate::dialog::{Ask, confirm};
use crate::snack::{self, Action};

pub fn say(text: impl Into<String>, cx: &mut App) {
    snack::show(Severity::Info, text.into(), Vec::new(), cx);
}

pub fn failed(text: impl Into<String>, cx: &mut App) {
    snack::show(Severity::Error, text.into(), Vec::new(), cx);
}

fn names(changes: &[AssetChange]) -> String {
    words::names(changes.iter().map(|c| c.asset.name.as_str()))
}

/// What Undo takes back: the change that was said last.
#[derive(Default)]
struct Last(Vec<AssetUndo>);

impl Global for Last {}

/// The button that takes `changes` back; none when nothing was changed.
fn undo(changes: &[AssetChange], cx: &mut App) -> Option<Action> {
    let back: Vec<AssetUndo> = changes.iter().filter_map(|c| c.undo.clone()).collect();
    if back.is_empty() {
        return None;
    }
    cx.default_global::<Last>().0 = back.clone();
    Some(Action::new("Undo", move |_, cx| {
        take_back(back.clone(), cx)
    }))
}

/// Ctrl+Z in the tab, also when the message has gone; false when there is nothing to take back.
pub fn undo_last(cx: &mut App) -> bool {
    let back = cx.default_global::<Last>().0.clone();
    if back.is_empty() {
        return false;
    }
    snack::hide(cx);
    take_back(back, cx);
    true
}

fn take_back(back: Vec<AssetUndo>, cx: &mut App) {
    cx.default_global::<Last>().0.clear();
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let answer = crate::rt::spawn(async move { engine.assets().undo(back).await });
    super::when(answer, cx, |done, cx| match done {
        Ok(_) => say("Taken back.", cx),
        Err(e) => failed(format!("Not taken back: {}", words::failure(&e)), cx),
    });
}

/// Says `text` about changes that were made, with Undo.
pub fn done(text: impl Into<String>, changes: &[AssetChange], cx: &mut App) {
    let back = undo(changes, cx);
    snack::show(Severity::Info, text.into(), back.into_iter().collect(), cx);
}

/// New assets were saved.
pub fn added(changes: &[AssetChange], cx: &mut App) {
    let text = match changes {
        [] => return,
        [one] => format!("Saved. Write @{} in any prompt.", one.asset.name),
        all => format!("Saved {}: {}.", words::assets(all.len()), names(all)),
    };
    done(text, changes, cx);
}

/// The open workflows with another version than the current one, as the sentences count them.
pub fn behind(asset: &Asset, cx: &App) -> Option<String> {
    let users = super::canvas(cx).map(|c| c.read(cx).asset_users(&asset.id));
    let mut seen = std::collections::HashSet::new();
    let uses: Vec<AssetUse> = users
        .unwrap_or_default()
        .into_iter()
        .filter(|u: &AssetUser| u.version != asset.current && seen.insert(u.uid))
        .map(|u| AssetUse {
            title: u.title,
            path: None,
            doc: Some(u.uid.to_string()),
            name: u.name,
            version: u.version,
        })
        .collect();
    words::behind(&uses.iter().collect::<Vec<_>>(), asset.current)
}

/// An asset was changed.
pub fn edited(changes: &[AssetChange], cx: &mut App) {
    let Some(change) = changes.first().filter(|c| c.undo.is_some()) else {
        return;
    };
    let asset = change.asset.clone();
    if !change.new_version {
        return done(format!("Saved @{}.", asset.name), changes, cx);
    }
    let mut text = format!("Saved as version {}.", asset.current);
    let mut actions = Vec::new();
    if let Some(who) = behind(&asset, cx) {
        text = format!("{text} {who}");
        let label = if who.starts_with("1 ") {
            "Update It"
        } else {
            "Update Them"
        };
        actions.push(Action::new(label, move |_, cx| update(&asset, cx)));
    }
    actions.extend(undo(changes, cx));
    snack::show(Severity::Info, text, actions, cx);
}

/// The open workflows take the current version.
pub fn update(asset: &Asset, cx: &mut App) {
    let Some(canvas) = super::canvas(cx) else {
        return;
    };
    let n = canvas.update(cx, |c, cx| c.update_asset(asset, cx));
    let who = match n {
        0 => return say("Every open workflow has this version.", cx),
        1 => "1 workflow uses".to_owned(),
        n => format!("{n} workflows use"),
    };
    say(
        format!(
            "{who} version {} now. Undo in a workflow takes it back there.",
            asset.current
        ),
        cx,
    );
}

/// Deletes assets: at once when no workflow uses them, after a question that names the workflows when some do. They wait
/// in Deleted for 30 days.
pub fn delete(
    which: Vec<(AssetId, String)>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(&mut Window, &mut App) + 'static,
) {
    let Some(engine) = super::engine(cx).filter(|_| !which.is_empty()) else {
        return;
    };
    let ids: Vec<AssetId> = which.iter().map(|(id, _)| id.clone()).collect();
    let asked = {
        let (engine, ids) = (engine.clone(), ids.clone());
        crate::rt::spawn(async move {
            let mut uses = Vec::new();
            for id in ids {
                uses.extend(engine.assets().used_by(id).await?);
            }
            Ok::<_, graft_core::CoreError>(uses)
        })
    };
    super::when_in(asked, window, cx, move |uses, window, cx| {
        let go = move |window: &mut Window, cx: &mut App| {
            let answer = crate::rt::spawn(async move { engine.assets().delete(ids).await });
            super::when_in(answer, window, cx, move |gone, window, cx| match gone {
                Ok(changes) => {
                    done(format!("Deleted {}.", names(&changes)), &changes, cx);
                    then(window, cx);
                }
                Err(e) => failed(format!("Not deleted: {}", words::failure(&e)), cx),
            });
        };
        match uses {
            Ok(uses) if uses.is_empty() => go(window, cx),
            Ok(uses) => {
                let names: Vec<String> = which.into_iter().map(|(_, name)| name).collect();
                let (title, text) = words::delete_question(&names, &uses);
                let ask = Ask::new(title, "Delete").text(text);
                confirm(ask, window, cx, go);
            }
            Err(e) => failed(format!("Not deleted: {}", words::failure(&e)), cx),
        }
    });
}
