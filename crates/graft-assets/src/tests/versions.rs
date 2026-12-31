//! Versions, revisions, Undo, deleting, and what never gets lost by them.

use super::*;
use graft_types::{AssetCall, AssetFile, AssetReply, AssetUndo};

fn changes(lib: &Library, call: AssetCall) -> crate::Result<Vec<AssetChange>> {
    match lib.call(call)? {
        AssetReply::Changes(c) => Ok(c),
        AssetReply::Change(c) => Ok(vec![*c]),
        other => panic!("{other:?}"),
    }
}

fn undo(lib: &Library, u: Option<AssetUndo>) -> crate::Result<Asset> {
    let call = AssetCall::Undo {
        changes: vec![u.unwrap()],
    };
    changes(lib, call).map(|mut c| c.remove(0).asset)
}

fn labels(files: &[AssetFile]) -> Vec<&str> {
    files.iter().map(|f| f.label.as_str()).collect()
}

#[test]
fn one_save_is_at_most_one_version() {
    let h = Home::new("save");
    let lib = h.open();
    let files = vec![
        h.text("face.txt"),
        h.text("My voice (1).txt").label("voice"),
    ];
    let a = lib.add(new("mira", files)).unwrap().asset;
    assert_eq!(labels(&a.versions[0].files), ["face", "voice"]);
    // Name, type, tags and picture descriptions make none.
    let e = AssetEdit {
        name: Some("mira_old".into()),
        kind: Some(AssetKind::Character),
        tags: Some(vec![
            " rain  film ".into(),
            "Rain film".into(),
            String::new(),
        ]),
        alt: Some([(a.versions[0].files[0].sha256.to_string(), "a face".into())].into()),
        ..AssetEdit::default()
    };
    let c = edit(&lib, &a, e);
    assert!(!c.new_version);
    assert_eq!((c.asset.versions.len(), c.asset.tags.len()), (1, 1));
    // All else together makes one.
    let keep = |i: usize| FileInput::keep(a.versions[0].files[i].sha256.clone());
    let e = AssetEdit {
        called: Some("the woman".into()),
        description: Some(" grey hair ".into()),
        files: Some(vec![keep(1), keep(0), h.text("side.txt")]),
        ..AssetEdit::default()
    };
    let c = edit(&lib, &c.asset, e);
    assert!(c.new_version);
    let now = c.asset.now().unwrap();
    assert_eq!((now.n, now.description.as_str()), (2, "grey hair"));
    assert_eq!(labels(&now.files), ["voice", "face", "side"]);
    // The same again changes nothing.
    let same = edit(&lib, &c.asset, describe("grey hair"));
    assert!(same.undo.is_none() && same.asset == c.asset);
    // Reopened, everything is as it was.
    assert_eq!(h.open().get(&a.id).unwrap(), c.asset);
    check_whole(&lib);
}

#[test]
fn labels_are_unique_and_an_asset_has_a_file() {
    let h = Home::new("labels");
    let lib = h.open();
    let twice = vec![h.text("a.txt").label("Face"), h.text("b.txt").label("face")];
    assert!(matches!(
        lib.add(new("x", twice)).unwrap_err(),
        AssetError::LabelTaken { .. }
    ));
    assert!(lib.add(new("x", vec![])).is_err());
    let made_free = vec![h.text("a.txt"), h.text("b.txt").label("a"), h.text("c.txt")];
    let a = lib.add(new("x", made_free)).unwrap().asset;
    assert_eq!(labels(&a.versions[0].files), ["a_2", "a", "c"]);
    let e = AssetEdit {
        files: Some(vec![]),
        ..AssetEdit::default()
    };
    assert!(lib.edit(&a.id, a.rev, e).is_err());
}

#[test]
fn every_change_can_be_taken_back_and_no_version_number_comes_twice() {
    let h = Home::new("undo");
    let lib = h.open();
    let made = lib.add(new("mira", vec![h.text("a.txt")])).unwrap();
    let v2 = edit(&lib, &made.asset, describe("two"));
    let back = undo(&lib, v2.undo.clone()).unwrap();
    assert_eq!((back.current, back.versions.len(), back.rev), (1, 2, 3));
    // A workflow that uses version 2 still finds it, and the next one is 3.
    let v3 = edit(&lib, &back, describe("three"));
    assert_eq!(v3.asset.current, 3);
    let gone = changes(
        &lib,
        AssetCall::RemoveVersions {
            id: made.asset.id.clone(),
            rev: v3.asset.rev,
            versions: vec![1, 2],
        },
    )
    .unwrap()
    .remove(0);
    assert_eq!(gone.asset.versions.len(), 1);
    let again = undo(&lib, gone.undo).unwrap();
    assert_eq!(again.versions.len(), 3);
    // An Undo is a change too.
    let redo = AssetUndo {
        id: again.id.clone(),
        rev: again.rev,
    };
    let redone = undo(&lib, Some(redo)).unwrap();
    // Undoing never loses a version, so the three are still there.
    assert_eq!((redone.current, redone.versions.len()), (3, 3));
    // An older change cannot be taken back over a newer one.
    assert!(matches!(
        undo(&lib, v2.undo).unwrap_err(),
        AssetError::Outdated { .. }
    ));
    // Making it can: it goes to Deleted, from where it comes back.
    let other = lib.add(new("tom", vec![h.text("t.txt")])).unwrap();
    undo(&lib, other.undo).unwrap();
    assert!(lib.find("tom").is_none());
    let q = AssetQuery {
        deleted: true,
        ..AssetQuery::default()
    };
    assert_eq!(lib.list(&q).unwrap().total, 1);
}

/// What an agent did in one message: it goes back in one step, unless somebody else changed the asset between.
#[test]
fn several_changes_of_one_asset_go_back_together() {
    let h = Home::new("chain");
    let lib = h.open();
    let a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap();
    let all = |list: Vec<&AssetChange>| AssetCall::Undo {
        changes: list.into_iter().map(|c| c.undo.clone().unwrap()).collect(),
    };
    let two = edit(&lib, &a.asset, describe("two"));
    let three = edit(&lib, &two.asset, describe("three"));
    let back = changes(&lib, all(vec![&two, &three])).unwrap().remove(0);
    assert_eq!((back.asset.current, back.asset.rev), (1, 4));
    // And forth again, with the one Undo that made.
    let forth = changes(&lib, all(vec![&back])).unwrap().remove(0);
    assert_eq!(forth.asset.now().unwrap().description, "three");
    // A change of the user's between two of the agent's: nothing goes back.
    let theirs = edit(&lib, &forth.asset, describe("mine"));
    let four = edit(&lib, &theirs.asset, describe("four"));
    let refused = changes(&lib, all(vec![&forth, &four])).unwrap_err();
    assert!(matches!(refused, AssetError::Outdated { .. }));
    assert_eq!(lib.get(&a.asset.id).unwrap().rev, four.asset.rev);
    // Making it is a change like the others.
    let b = lib.add(new("tom", vec![h.text("t.txt")])).unwrap();
    let more = edit(&lib, &b.asset, describe("more"));
    changes(&lib, all(vec![&b, &more])).unwrap();
    assert!(lib.find("tom").is_none());
}

#[test]
fn deleting_waits_and_a_name_given_away_is_not_taken_back() {
    let h = Home::new("delete");
    let lib = h.open();
    let a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap().asset;
    let b = lib.add(new("tom", vec![h.text("b.txt")])).unwrap().asset;
    let ids = vec![a.id.clone(), b.id.clone(), a.id.clone()];
    let gone = changes(&lib, AssetCall::Delete { ids }).unwrap();
    assert_eq!(gone.len(), 2);
    assert!(lib.names().unwrap().is_empty());
    lib.add(new("Mira", vec![h.text("c.txt")])).unwrap();
    // Both at once, the last first.
    let undos = gone.into_iter().map(|c| c.undo.unwrap()).collect();
    let back = changes(&lib, AssetCall::Undo { changes: undos }).unwrap();
    let names: Vec<&str> = back.iter().map(|c| c.asset.name.as_str()).collect();
    assert_eq!(names, ["tom", "mira_2"]);
    // After 30 days it goes, with its copies; the others stay.
    let id = b.id.clone();
    changes(&lib, AssetCall::Delete { ids: vec![id] }).unwrap();
    let item = lib.layout.deleted().join(format!("{}.json", b.id));
    lib.tidy();
    assert!(item.is_file());
    // The clock of the PC jumped: the file itself is new, so it stays.
    let json = fs::read_to_string(&item).unwrap();
    let at = json.split("\"deleted\": \"").nth(1).unwrap()[..20].to_owned();
    fs::write(
        &item,
        json.replace(
            &format!("\"deleted\": \"{at}\""),
            "\"deleted\": \"2020-01-01T00:00:00Z\"",
        ),
    )
    .unwrap();
    lib.refresh().unwrap();
    lib.tidy();
    assert!(item.is_file());
    age(&item, 31);
    for f in tree(&lib.layout.files()) {
        age(&f, 31);
    }
    lib.tidy();
    assert!(!item.exists() && !lib.layout.before().join(b.id.as_str()).exists());
    assert_eq!(check_whole(&lib), 2);
    assert_eq!(tree(&lib.layout.files()).len(), 2);
}

#[test]
fn only_copies_nothing_names_are_swept() {
    let h = Home::new("sweep");
    let lib = h.open();
    let a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap().asset;
    let e = AssetEdit {
        files: Some(vec![h.text("b.txt")]),
        ..AssetEdit::default()
    };
    edit(&lib, &a, e);
    let stray = lib.layout.files().join("00000000000000aa");
    fs::create_dir_all(&stray).unwrap();
    fs::write(stray.join("x.png"), "x").unwrap();
    fs::write(lib.layout.files().join(".part-1"), "x").unwrap();
    fs::write(lib.layout.files().join("mine.txt"), "put here by hand").unwrap();
    lib.tidy();
    // Young ones may belong to a change that is just being made.
    assert_eq!(tree(&lib.layout.files()).len(), 5);
    for f in tree(&lib.layout.files()) {
        age(&f, 2);
    }
    lib.tidy();
    let left = tree(&lib.layout.files());
    assert_eq!(left.len(), 3, "{left:?}");
    check_whole(&lib);
}

#[test]
fn an_item_that_cannot_be_read_is_left_alone_and_nothing_is_removed() {
    let h = Home::new("damaged");
    let lib = h.open();
    let mut ids = Vec::new();
    for n in ["cut", "newer", "other", "path", "good"] {
        ids.push(lib.add(new(n, vec![h.text(n)])).unwrap().asset.id);
    }
    let item = |i: usize| lib.layout.items().join(format!("{}.json", ids[i]));
    let json = |i: usize| fs::read_to_string(item(i)).unwrap();
    let bad = [
        json(0)[..200].to_owned(),
        json(1).replace("\"version\": 1,\n  \"id\"", "\"version\": 2,\n  \"id\""),
        json(2).replace(ids[2].as_str(), ids[4].as_str()),
        json(3).replace(
            "\"name\": \"path\"\n        }",
            "\"name\": \"../../x\"\n        }",
        ),
    ];
    for (i, text) in bad.iter().enumerate() {
        assert_ne!(*text, json(i));
        fs::write(item(i), text).unwrap();
    }
    for f in tree(&lib.layout.files()) {
        age(&f, 9);
    }
    let lib = h.open();
    lib.tidy();
    let list = lib.list(&AssetQuery::default()).unwrap();
    assert_eq!((list.total, list.damaged.len()), (1, 4));
    assert!(
        list.damaged
            .iter()
            .any(|d| d.message.contains("newer Graft"))
    );
    assert_eq!(tree(&lib.layout.files()).len(), 5);
    for id in &ids[..4] {
        assert!(matches!(
            lib.edit(id, 1, describe("x")).unwrap_err(),
            AssetError::Damaged { .. }
        ));
        assert!(
            lib.call(AssetCall::Delete {
                ids: vec![id.clone()]
            })
            .is_err()
        );
    }
    for (i, text) in bad.iter().enumerate() {
        assert_eq!(json(i), *text);
    }
    // One of several is damaged: none is changed.
    let all = vec![ids[4].clone(), ids[0].clone()];
    assert!(lib.call(AssetCall::Delete { ids: all }).is_err());
    assert!(lib.find("good").is_some());
}

#[test]
fn what_a_later_graft_added_is_kept() {
    let h = Home::new("unknown");
    let lib = h.open();
    let a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap().asset;
    let path = lib.layout.items().join(format!("{}.json", a.id));
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    json["later"] = 1.into();
    json["versions"][0]["later"] = 2.into();
    json["versions"][0]["files"][0]["later"] = 3.into();
    fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    let lib = h.open();
    edit(&lib, &lib.get(&a.id).unwrap(), describe("x"));
    let now: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(now["later"], 1);
    assert_eq!(now["versions"][0]["files"][0]["later"], 3);
    assert_eq!(now["versions"][1]["later"], 2);
}

#[test]
fn the_folder_can_be_moved_and_another_graft_is_seen() {
    let h = Home::new("moved");
    let lib = h.open();
    let a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap().asset;
    let other = h.open();
    let b = edit(&other, &a, describe("from the other"));
    // This one still has the old state in memory; the write reads the disk first.
    assert!(matches!(
        lib.edit(&a.id, a.rev, describe("mine")).unwrap_err(),
        AssetError::Outdated { rev: 2, .. }
    ));
    assert_eq!(lib.get(&a.id).unwrap(), b.asset);
    edit(&other, &b.asset, describe("again"));
    assert_eq!(lib.refresh().unwrap(), std::slice::from_ref(&a.id));
    assert_eq!(lib.refresh().unwrap(), []);
    let to = h.0.join("elsewhere");
    fs::create_dir(&to).unwrap();
    fs::rename(h.0.join("assets"), to.join("assets")).unwrap();
    let moved = open(&to);
    assert_eq!(check_whole(&moved), 1);
}

#[test]
fn twenty_states_are_kept_and_the_last_use_is_no_change() {
    let h = Home::new("before");
    let lib = h.open();
    let mut a = lib.add(new("mira", vec![h.text("a.txt")])).unwrap().asset;
    for i in 0..30 {
        a = edit(&lib, &a, describe(&format!("{i}"))).asset;
    }
    assert_eq!(tree(&lib.layout.before()).len(), 20);
    assert_eq!(a.versions.len(), 31);
    let used = || {
        lib.call(AssetCall::Used {
            ids: [a.id.clone()].into(),
        })
        .unwrap()
    };
    used();
    let now = lib.get(&a.id).unwrap();
    assert!(now.used.is_some());
    assert_eq!(now.rev, a.rev);
    let path = lib.layout.items().join(format!("{}.json", a.id));
    let before = fs::metadata(&path).unwrap().modified().unwrap();
    used();
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), before);
    assert_eq!(tree(&lib.layout.before()).len(), 20);
}

#[test]
fn search_sort_counts_tags_and_duplicate() {
    let h = Home::new("search");
    let lib = h.open();
    let add = |name: &str, kind, text: &str, tags: &[&str]| {
        lib.add(NewAsset {
            kind: Some(kind),
            description: text.into(),
            tags: tags.iter().map(|t| t.to_string()).collect(),
            ..new(name, vec![h.text(&format!("{name}.txt"))])
        })
        .unwrap()
        .asset
    };
    let mira = add(
        "Mira",
        AssetKind::Character,
        "a woman, green raincoat",
        &["Rain film"],
    );
    let rain = add("rain", AssetKind::Place, "a street", &["client"]);
    add("harbour", AssetKind::Place, "boats in the RAIN", &[]);
    let names = |q: AssetQuery| -> Vec<String> {
        let l = lib.list(&q).unwrap();
        l.assets.into_iter().map(|a| a.name).collect()
    };
    let text = |t: &str| AssetQuery {
        text: t.into(),
        ..AssetQuery::default()
    };
    // The name first, then tags, then the description.
    assert_eq!(names(text("rain")), ["rain", "Mira", "harbour"]);
    assert_eq!(names(text("@mira GREEN")), ["Mira"]);
    assert_eq!(names(text("nothing")), [""; 0]);
    let q = AssetQuery {
        kind: Some(AssetKind::Place),
        sort: graft_types::AssetSort::Name,
        limit: Some(1),
        offset: 1,
        ..AssetQuery::default()
    };
    assert_eq!(names(q), ["rain"]);
    let q = AssetQuery {
        tag: Some("rain FILM".into()),
        ..AssetQuery::default()
    };
    assert_eq!(names(q), ["Mira"]);
    let done = changes(
        &lib,
        AssetCall::Tag {
            ids: vec![mira.id.clone(), rain.id.clone()],
            add: vec!["client".into()],
            remove: vec!["RAIN film".into()],
        },
    )
    .unwrap();
    // The second has the tag already.
    assert_eq!(done.len(), 1);
    let counts = lib.list(&AssetQuery::default()).unwrap().counts;
    assert_eq!((counts.all, counts.kinds[&AssetKind::Place]), (3, 2));
    assert_eq!(counts.tags, [("client".to_owned(), 2)].into());
    assert!(counts.bytes > 0);
    let copy = changes(
        &lib,
        AssetCall::Duplicate {
            id: mira.id.clone(),
        },
    )
    .unwrap();
    assert_eq!(copy[0].asset.name, "Mira_2");
    assert_ne!(copy[0].asset.id, mira.id);
    assert_eq!(
        lib.list(&AssetQuery::default()).unwrap().counts.bytes,
        counts.bytes
    );
}
