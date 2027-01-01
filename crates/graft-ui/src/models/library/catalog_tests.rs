//! The library's lists: what is suggested, what a search finds, what the choices leave out.

use super::*;
use serde_json::{Value, json};

/// A card with two sizes; `terms` is the licence of both.
pub(crate) fn info(id: &str, title: &str, section: &str, pick: bool, terms: &str) -> ModelCardInfo {
    let model = |id: &str| json!({"plugin": "p", "model": id, "title": id, "bytes": 1000, "left_bytes": 1000});
    let version = |label: &str, fit: &str| {
        json!({
            "label": label, "models": [model(&format!("{id}-{label}"))], "parts": [model("reader")],
            "template": "zimage-turbo", "bytes": 1000, "download_bytes": 2000, "card_bytes": 1,
            "fit": fit, "installed": false,
        })
    };
    let licence = json!({"name": "l", "url": null, "terms": terms, "gated": false});
    let whole: Value = json!({
        "plugin": "p", "id": id, "title": title, "maker": format!("{title} Labs"), "section": section,
        "summary": "Does one thing well", "pick": pick, "recommended": 0,
        "versions": [version("big", "fits"), version("small", "slower")],
        "installed": false, "ready": false, "downloading": false, "needs_token": false,
        "license": licence, "terms": terms,
    });
    serde_json::from_value(whole).expect("a card")
}

/// A model a plugin declares, not installed.
pub(crate) fn declared(id: &str, kind: &str, bytes: u64) -> DeclaredModelInfo {
    let name = format!("{kind}/p/{id}");
    let whole: Value = json!({
        "plugin": "p", "name": name, "digest": "a".repeat(64),
        "model": {"id": id, "title": id, "kind": kind,
            "source": {"type": "hugging_face", "repo": "o/n", "revision": "c0"},
            "files": [{"path": "x.safetensors", "size": bytes, "sha256": "a".repeat(64)}]},
        "plan": {"plugin": "p", "model": id, "title": id, "kind": kind, "folder": false, "dest": "/models/x",
            "name": name, "source": "huggingface.co/o/n", "gated": false, "files": [],
            "total_bytes": bytes, "download_bytes": bytes, "installed": false},
    });
    serde_json::from_value(whole).expect("a declared model")
}

pub(crate) fn all() -> Catalog {
    let cards = vec![
        info("mesh", "Mesh Maker", "3d", true, "free"),
        info("photo", "Photo One", "pictures", true, "free"),
        info("paint", "Paint Two", "pictures", true, "non_commercial"),
        info("sketch", "Sketch", "pictures", false, "free"),
        info("clip", "Clip", "video", true, "free"),
        info("choir", "Choir", "music", true, "free"),
        info("odd", "Odd", "something new", false, "free"),
    ];
    Catalog::new(
        cards,
        Vec::new(),
        Some(("A card".into(), 16 << 30)),
        HashMap::new(),
    )
}

fn ids(cards: &[&Arc<Entry>]) -> String {
    let ids: Vec<&str> = cards.iter().map(|e| &*e.info.id).collect();
    ids.join(" ")
}

fn shown(rows: &[Row<Line>]) -> Vec<String> {
    (rows.iter())
        .map(|row| match row {
            Row::Cards(cards) => cards.join(" ").replace("p/", ""),
            Row::Other(Line::Heading(text, _)) => format!("# {text}"),
            Row::Other(line) => format!("{line:?}"),
        })
        .collect()
}

#[test]
fn the_first_choices_take_turns_and_3d_is_never_one() {
    assert_eq!(ids(&all().picks()), "photo clip choir paint");
}

#[test]
fn discover_shows_each_card_once_and_no_3d() {
    let rows = shown(&discover(&all(), Filter::default(), 3));
    let expected = [
        "# Good first choices",
        "photo clip choir",
        "# Make pictures",
        "paint sketch",
    ];
    assert_eq!(rows, expected);
    // Its section is there, as the last one with a name of its own.
    let last = SECTIONS.iter().rposition(|s| s.id != "other");
    assert_eq!(last.map(|ix| SECTIONS[ix].id), Some("3d"));
    assert_eq!(
        all().of("other").count(),
        1,
        "an unknown section is no loss"
    );
}

#[test]
fn a_search_finds_names_first_uses_and_makers_and_3d_last() {
    let all = all();
    assert_eq!(
        ids(&all.search("PHOTO")),
        "photo paint sketch",
        "photo is a word for pictures"
    );
    assert_eq!(ids(&all.search("choir labs")), "choir");
    assert_eq!(ids(&all.search("song")), "choir");
    assert_eq!(ids(&all.search("non-commercial")), "paint");
    assert!(ids(&all.search("one thing")).ends_with("mesh"));
    assert!(all.search("photo song").is_empty());
    let none = found(&all, "zzqx", Filter::default(), 3);
    assert_eq!(shown(&none), ["Nothing"]);
}

#[test]
fn what_the_choices_leave_out_is_counted() {
    let mut cards = vec![
        info("photo", "Photo", "pictures", true, "free"),
        info("paint", "Paint", "pictures", true, "non_commercial"),
        info("huge", "Huge", "pictures", true, "free"),
    ];
    cards[2].recommended = 1;
    let all = Catalog::new(cards, Vec::new(), None, HashMap::new());
    let of = |fits, free| shown(&page(&all.shelf("pictures"), Filter { fits, free }, 4));
    assert_eq!(of(false, false).join(", ").matches("Hidden").count(), 0);
    assert_eq!(of(true, false)[1], "Hidden(1)");
    assert_eq!(of(true, true), ["photo", "Hidden(2)"]);
}

#[test]
fn a_link_is_told_from_words() {
    let links = [
        "https://huggingface.co/a/b",
        "civitai.com/models/1",
        "owner/name",
    ];
    for link in links {
        assert!(is_link(link), "{link}");
    }
    for words in ["voice", "text / picture", "", "wan 2.2", "a/b/c d"] {
        assert!(!is_link(words), "{words}");
    }
    let rows = found(&all(), "owner/name", Filter::default(), 3);
    assert_eq!(shown(&rows), ["Link"]);
}

#[test]
fn a_shared_part_says_who_else_needs_it() {
    let all = all();
    let e = all.get("p/photo").expect("a card");
    let part = &e.best().parts[0];
    assert!(
        all.role(part, e, false)
            .contains("6 other models use it too")
    );
    assert_eq!(all.role(&e.best().models[0], e, true), "the model");
}

#[test]
fn a_shot_opens_with_a_version_its_workflow_is_for() {
    let whole = Entry::new(info("z-image-turbo", "Z", "pictures", true, "free"));
    let mut version = whole.best().clone();
    assert!(matches!(whole.opens(&version), Some(Opens::Shot(_))));
    version.by_hand = true;
    assert!(matches!(whole.opens(&version), Some(Opens::Template(_))));
    version.template = None;
    assert!(whole.opens(&version).is_none());
}

#[test]
fn every_card_of_the_packs_has_its_section_and_a_cover() {
    let packs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let mut cards = 0;
    for pack in std::fs::read_dir(packs).expect("the packs").flatten() {
        let Ok(text) = std::fs::read_to_string(pack.path().join("graft-plugin.json")) else {
            continue;
        };
        let manifest: Value = serde_json::from_str(&text).expect("a manifest");
        for card in manifest["cards"].as_array().into_iter().flatten() {
            let (id, of) = (
                card["id"].as_str().unwrap(),
                card["section"].as_str().unwrap(),
            );
            assert_ne!(section(of).id, "other", "{id}");
            let art = art(id).unwrap_or_else(|| panic!("{id} has no artwork"));
            assert!(art.cover.is_file(), "{id} has no cover");
            cards += 1;
        }
    }
    assert!(cards > 60, "{cards}");
}
