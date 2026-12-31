//! Export and import, and archives somebody made to do harm.

use super::*;
use graft_types::{
    AssetCall, AssetLora, AssetReply, FileSource, ImportChoice, ImportState, Sha256, fs_util::hex,
};
use sha2::Digest;
use std::io::Write;
use zip::{ZipWriter, write::SimpleFileOptions};

fn export(lib: &Library, ids: Vec<AssetId>, to: &Path, all_versions: bool) {
    let target = to.to_owned();
    lib.call(AssetCall::Export {
        ids,
        target,
        all_versions,
    })
    .unwrap();
}

fn import(lib: &Library, file: &Path, choices: Vec<ImportChoice>) -> crate::Result<Vec<Asset>> {
    let file = file.to_owned();
    match lib.call(AssetCall::Import { file, choices })? {
        AssetReply::Changes(c) => Ok(c.into_iter().map(|c| c.asset).collect()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn assets_go_to_another_pc_and_come_back() {
    let (h, there) = (Home::new("export"), Home::new("import"));
    let lib = h.open();
    // Windows cannot even make this one.
    let odd = if cfg!(windows) { "film.txt" } else { "CON.txt" };
    let film = h.file(odd, "a film");
    let link = FileInput::of(FileSource::Path {
        path: film.clone(),
        link: true,
    });
    let lora = AssetLora {
        sha256: Sha256::new("a".repeat(64)),
        name: "mira.safetensors".into(),
        family: "qwen_image".into(),
        strength: 0.8,
        words: "mira_v1".into(),
        source: Some("https://example.com/mira".into()),
        extra: Default::default(),
    };
    let first = NewAsset {
        loras: vec![lora.clone()],
        ..new("mira", vec![h.text("face.txt"), link])
    };
    let a = lib.add(first).unwrap().asset;
    let a = edit(&lib, &a, describe("two")).asset;
    let zip = h.0.join("mira.assets.zip");
    export(&lib, vec![a.id.clone()], &zip, false);
    // Neither the place of the linked file nor anything else of this PC is in it.
    let raw = fs::read(&zip).unwrap();
    let home = h.0.file_name().unwrap().to_string_lossy().into_owned();
    assert!(!raw.windows(home.len()).any(|w| w == home.as_bytes()));

    let other = there.open();
    let AssetReply::Plan(plan) = other
        .call(AssetCall::ImportPlan { file: zip.clone() })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(plan.assets[0].state, ImportState::New);
    assert!(plan.bytes > 0 && tree(&other.layout.root).iter().all(|p| p.ends_with("lock")));
    let got = import(&other, &zip, vec![]).unwrap().remove(0);
    assert_eq!((got.current, got.versions.len()), (2, 1));
    let files = &got.now().unwrap().files;
    assert!(files.iter().all(|f| f.link.is_none()));
    assert_eq!(files[1].name, disk::safe_name(odd));
    assert_eq!(got.now().unwrap().loras, [lora]);
    check_whole(&other);
    // Again: nothing to add.
    assert!(import(&other, &zip, vec![]).unwrap().is_empty());
    // Changed there, and at home as well: both keep what they have and get what they have not.
    let changed = edit(&other, &got, describe("from there")).asset;
    export(&other, vec![got.id.clone()], &zip, true);
    let mine = edit(&lib, &a, describe("from here")).asset;
    let merged = import(&lib, &zip, vec![]).unwrap().remove(0);
    let words: Vec<(u32, &str)> = merged
        .versions
        .iter()
        .map(|v| (v.n, v.description.as_str()))
        .collect();
    assert_eq!(
        words,
        [(1, ""), (2, "two"), (3, "from here"), (4, "from there")]
    );
    assert_eq!((mine.current, changed.current, merged.current), (3, 3, 4));
    check_whole(&lib);
    // The linked original is still linked at home.
    assert!(merged.versions[0].files[1].link.is_some());
}

#[test]
fn an_export_never_replaces_a_linked_original() {
    let h = Home::new("over");
    let lib = h.open();
    let film = h.file("film.mov", "the only copy");
    let link = FileInput::of(FileSource::Path {
        path: film.clone(),
        link: true,
    });
    let a = lib.add(new("film", vec![link])).unwrap().asset;
    let over = AssetCall::Export {
        ids: vec![a.id],
        target: film.clone(),
        all_versions: false,
    };
    assert!(lib.call(over).is_err());
    assert_eq!(fs::read(&film).unwrap(), b"the only copy");
}

#[test]
fn a_name_that_is_taken_gets_another_or_the_one_chosen() {
    let (h, there) = (Home::new("from"), Home::new("to"));
    let lib = h.open();
    let ids: Vec<AssetId> = ["mira", "tom", "kit"]
        .iter()
        .map(|n| lib.add(new(n, vec![h.text(n)])).unwrap().asset.id)
        .collect();
    let zip = h.0.join("x.assets.zip");
    export(&lib, ids.clone(), &zip, false);
    let other = there.open();
    other.add(new("Mira", vec![there.text("m.txt")])).unwrap();
    let AssetReply::Plan(plan) = other
        .call(AssetCall::ImportPlan { file: zip.clone() })
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(plan.assets[0].name, "mira_2");
    assert_eq!(plan.assets[0].state, ImportState::NameTaken);
    let choices = vec![
        ImportChoice {
            id: ids[1].clone(),
            name: Some("thomas".into()),
            skip: false,
        },
        ImportChoice {
            id: ids[2].clone(),
            name: None,
            skip: true,
        },
    ];
    let got = import(&other, &zip, choices).unwrap();
    let names: Vec<&str> = got.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["mira_2", "thomas"]);
    assert_eq!(tree(&other.layout.files()).len(), 3);
}

#[test]
fn an_export_is_whole_or_not_there() {
    let h = Home::new("whole");
    let lib = h.open();
    let a = lib.add(new("a", vec![h.text("a.txt")])).unwrap().asset;
    let b = lib.add(new("b", vec![h.text("b.txt")])).unwrap().asset;
    fs::write(
        lib.layout.path_of(&b.versions[0].files[0]),
        "damaged by hand",
    )
    .unwrap();
    let target = h.file("old.assets.zip", "an older export");
    let call = |target: PathBuf| {
        lib.call(AssetCall::Export {
            ids: vec![a.id.clone(), b.id.clone()],
            target,
            all_versions: false,
        })
    };
    assert!(call(target.clone()).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"an older export");
    // Of the same length, so it is only seen while it is copied.
    fs::write(
        lib.layout.path_of(&b.versions[0].files[0]),
        "THE TEXT OF b.txt",
    )
    .unwrap();
    assert!(call(target.clone()).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"an older export");
    assert_eq!(
        tree(&h.0)
            .iter()
            .filter(|p| p.to_string_lossy().ends_with(".part"))
            .count(),
        0
    );
    let ids = vec![a.id.clone()];
    let target = lib.layout.items().join("x.zip");
    let inside = AssetCall::Export {
        ids,
        target,
        all_versions: false,
    };
    assert!(lib.call(inside).is_err());
}

/// An archive with one asset, changed by `list`, and what `more` writes into it.
fn archive(
    h: &Home,
    list: impl FnOnce(&mut serde_json::Value),
    more: impl FnOnce(&mut ZipWriter<fs::File>),
) -> PathBuf {
    let sha = hex(&sha2::Sha256::digest(b"hello"));
    let mut json = serde_json::json!({
        "format": "graft.assets", "version": 1, "assets": [{
            "format": "graft.asset", "version": 1, "id": format!("as_{}", "1".repeat(32)), "rev": 1,
            "name": "evil", "kind": "character", "made": "2026-12-31T00:00:00Z", "changed": "2026-12-31T00:00:00Z",
            "current": 1,
            "versions": [{"n": 1, "made": "2026-12-31T00:00:00Z", "files": [{
                "label": "face", "kind": "picture", "sha256": sha, "bytes": 5, "mime": "image/png", "name": "face.png"}]}]
        }]
    });
    list(&mut json);
    let path = h.0.join("evil.assets.zip");
    let mut zip = ZipWriter::new(fs::File::create(&path).unwrap());
    let plain = SimpleFileOptions::default();
    zip.start_file("assets.json", plain).unwrap();
    zip.write_all(&serde_json::to_vec(&json).unwrap()).unwrap();
    zip.start_file(format!("files/{}/face.png", &sha[..16]), plain)
        .unwrap();
    zip.write_all(b"hello").unwrap();
    more(&mut zip);
    zip.finish().unwrap();
    path
}

fn entry(name: &'static str) -> impl FnOnce(&mut ZipWriter<fs::File>) {
    move |z| {
        z.start_file(name, SimpleFileOptions::default()).unwrap();
        z.write_all(b"evil").unwrap();
    }
}

#[test]
fn a_good_archive_made_by_hand_comes_in() {
    let (h, there) = (Home::new("hand"), Home::new("good"));
    let zip = archive(&h, |_| {}, |_| {});
    let got = import(&there.open(), &zip, vec![]).unwrap().remove(0);
    // What the list says about the file is not believed.
    let f = &got.versions[0].files[0];
    assert_eq!(
        (f.kind, f.mime.as_str()),
        (graft_types::FileKind::Text, "text/plain")
    );
}

#[test]
fn a_bad_archive_writes_nothing_anywhere() {
    type List = Box<dyn FnOnce(&mut serde_json::Value)>;
    type More = Box<dyn FnOnce(&mut ZipWriter<fs::File>)>;
    fn list(f: impl FnOnce(&mut serde_json::Value) + 'static) -> (List, More) {
        (Box::new(f), Box::new(|_| {}))
    }
    fn more(f: impl FnOnce(&mut ZipWriter<fs::File>) + 'static) -> (List, More) {
        (Box::new(|_| {}), Box::new(f))
    }
    let file = |v: &mut serde_json::Value, key: &str, value: serde_json::Value| {
        v["assets"][0]["versions"][0]["files"][0][key] = value;
    };
    let cases: Vec<(&str, (List, More))> = vec![
        ("up", more(entry("../out.txt"))),
        ("up inside", more(entry("files/../../out.txt"))),
        ("absolute", more(entry("/tmp/graft-evil-out.txt"))),
        ("drive", more(entry("C:/out.txt"))),
        ("backslash", more(entry("files\\..\\..\\out.txt"))),
        ("elsewhere", more(entry("items/as_1.json"))),
        ("in other letters", more(entry("ASSETS.json"))),
        (
            "a link",
            more(|z| {
                z.add_symlink("files/link", "/etc/passwd", SimpleFileOptions::default())
                    .unwrap();
            }),
        ),
        (
            "id up",
            list(|v| v["assets"][0]["id"] = "../../../out".into()),
        ),
        (
            "id long",
            list(|v| v["assets"][0]["id"] = "as_/../../out".into()),
        ),
        (
            "name up",
            list(move |v| file(v, "name", "../../../out.png".into())),
        ),
        ("name device", list(move |v| file(v, "name", "CON".into()))),
        ("hash short", list(move |v| file(v, "sha256", "ab".into()))),
        (
            "hash odd",
            list(move |v| file(v, "sha256", "é".repeat(64).into())),
        ),
        (
            "other content",
            list(move |v| {
                let sha = hex(&sha2::Sha256::digest(b"hello"));
                // The same place in the archive, another hash.
                file(
                    v,
                    "sha256",
                    format!("{}{}", &sha[..16], "0".repeat(48)).into(),
                );
            }),
        ),
        ("smaller", list(move |v| file(v, "bytes", 4.into()))),
        ("larger", list(move |v| file(v, "bytes", 6.into()))),
        (
            "missing",
            list(move |v| file(v, "name", "other.png".into())),
        ),
        ("label", list(move |v| file(v, "label", "a.b/c".into()))),
        ("no version", list(|v| v["assets"][0]["current"] = 7.into())),
        (
            "no files",
            list(|v| v["assets"][0]["versions"][0]["files"] = serde_json::json!([])),
        ),
        (
            "twice",
            list(|v| {
                let a = v["assets"][0].clone();
                v["assets"].as_array_mut().unwrap().push(a);
            }),
        ),
        ("newer", list(|v| v["version"] = 2.into())),
        (
            "no list",
            list(|v| *v = serde_json::json!({"format": "something"})),
        ),
        ("empty", list(|v| v["assets"] = serde_json::json!([]))),
    ];
    let h = Home::new("bad");
    let there = Home::new("target");
    let lib = there.open();
    for (what, (list, more)) in cases {
        let zip = archive(&h, list, more);
        let file = zip.clone();
        // Only unpacking shows that a file has other content.
        let seen = lib.call(AssetCall::ImportPlan { file }).is_err();
        assert!(seen || what == "other content", "{what}");
        let e = import(&lib, &zip, vec![]).unwrap_err();
        assert!(matches!(e, AssetError::BadBundle { .. }), "{what}: {e}");
        let left: Vec<PathBuf> = tree(&there.0)
            .into_iter()
            .filter(|p| !p.ends_with("lock"))
            .collect();
        assert!(left.is_empty(), "{what}: {left:?}");
        assert_eq!(tree(&h.0), [zip], "{what}");
    }
    for bytes in [&b""[..], b"PK", b"not a zip at all"] {
        let zip = h.file("x.assets.zip", bytes);
        assert!(import(&lib, &zip, vec![]).is_err());
    }
}

/// A link in the list would make a file of this PC part of the asset, and of the next export.
#[test]
fn an_archive_cannot_point_at_a_file_of_this_pc() {
    let h = Home::new("point");
    let there = Home::new("pointed");
    let secret = there.file("secret.txt", "hello");
    let path = secret.to_string_lossy().into_owned();
    let zip = archive(
        &h,
        move |v| {
            v["assets"][0]["versions"][0]["files"][0]["link"] =
                serde_json::json!({"path": path, "size": 5, "mtime": "0.0"});
        },
        |_| {},
    );
    let lib = there.open();
    let got = import(&lib, &zip, vec![]).unwrap().remove(0);
    let f = &got.versions[0].files[0];
    assert!(f.link.is_none());
    assert!(lib.layout.path_of(f).starts_with(&lib.layout.root));
}

#[test]
fn an_archive_with_too_many_entries_is_refused() {
    let h = Home::new("many");
    let zip = archive(
        &h,
        |_| {},
        |z| {
            let plain =
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            // Two are there already.
            for i in 0..99_999 {
                z.start_file(format!("files/{i}"), plain).unwrap();
            }
        },
    );
    let e = import(&h.open(), &zip, vec![]).unwrap_err();
    assert!(e.to_string().contains("too many"), "{e}");
}

#[test]
fn an_import_needs_its_room_and_does_not_write_over_a_damaged_item() {
    let (h, there) = (Home::new("room"), Home::new("damaged"));
    let zip = archive(&h, |_| {}, |_| {});
    let lib = there.open();
    *crate::store::lock(&lib.free) = Some(3);
    let e = import(&lib, &zip, vec![]).unwrap_err();
    assert_eq!(e, AssetError::NoRoom { needed: 2 });
    *crate::store::lock(&lib.free) = None;
    fs::create_dir_all(lib.layout.items()).unwrap();
    let item = lib
        .layout
        .items()
        .join(format!("as_{}.json", "1".repeat(32)));
    fs::write(&item, "half").unwrap();
    let e = import(&lib, &zip, vec![]).unwrap_err();
    assert!(matches!(e, AssetError::Damaged { .. }), "{e}");
    assert_eq!(fs::read(&item).unwrap(), b"half");
}

#[test]
fn a_character_card_becomes_an_asset() {
    let h = Home::new("card");
    let card = h.0.join("mira");
    fs::create_dir(&card).unwrap();
    for n in ["ref_1.png", "ref_2.png"] {
        fs::write(
            card.join(n),
            media::png(n.len() as u32 + 3, 5, |_| [n.as_bytes()[4], 0, 0, 255]),
        )
        .unwrap();
    }
    let write = |images: &str| {
        let json = format!(
            r#"{{"name": "Mira Lind", "description": "grey hair", "trigger_words": ["mira_v1"], "lora": "mira.safetensors",
                "lora_strength": 0.7, "images": [{images}]}}"#
        );
        fs::write(card.join("character.json"), json).unwrap();
    };
    write(r#""ref_1.png", "ref_2.png""#);
    let lib = h.open();
    let a = import(&lib, &card, vec![]).unwrap().remove(0);
    assert_eq!(
        (a.name.as_str(), a.kind),
        ("Mira_Lind", AssetKind::Character)
    );
    // The LoRA is not installed: its words are not lost.
    assert_eq!(a.versions[0].description, "mira_v1, grey hair");
    assert_eq!(a.versions[0].files.len(), 2);
    assert!(
        import(&lib, &card.join("character.json"), vec![])
            .unwrap()
            .is_empty()
    );
    // Installed, it is pointed to.
    crate::store::lock(&lib.options).find_lora = Some(std::sync::Arc::new(|name| {
        (name == "mira.safetensors").then(|| AssetLora {
            sha256: Sha256::new("b".repeat(64)),
            name: name.into(),
            family: "sdxl".into(),
            strength: 1.0,
            words: String::new(),
            source: None,
            extra: Default::default(),
        })
    }));
    write(r#""ref_1.png""#);
    let a = import(&lib, &card, vec![]).unwrap().remove(0);
    let l = &a.versions[0].loras[0];
    assert_eq!((l.strength, l.words.as_str()), (0.7, "mira_v1"));
    assert_eq!(a.versions[0].description, "grey hair");
    h.file("secret.png", media::png(4, 4, |_| [0, 0, 0, 255]));
    write(r#""../secret.png""#);
    assert!(import(&lib, &card, vec![]).is_err());
    check_whole(&lib);
}
