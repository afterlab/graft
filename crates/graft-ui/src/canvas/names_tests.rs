use super::*;
use graft_types::{NodeId, PortName};
use serde_json::{Value, json};

fn at() -> InPortRef {
    InPortRef { node: NodeId::new("n"), port: PortName::new("text") }
}

fn table() -> AssetTable {
    let file = |label: &str, kind: &str, c: char| json!({"label": label, "kind": kind, "sha256": c.to_string().repeat(64)});
    let id = |c: char| format!("as_{}", c.to_string().repeat(32));
    let table = json!({
        "mira": {"id": id('1'), "version": 2, "kind": "character", "files": [file("face", "picture", 'a'), file("side", "picture", 'b'), file("full", "picture", 'c'), file("voice", "sound", 'd')]},
        "harbour": {"id": id('2'), "version": 1, "kind": "place", "files": [file("day", "picture", 'e'), file("dusk", "picture", 'f')]},
    });
    serde_json::from_value(table).unwrap()
}

/// What the engine says of @mira, with `more` over it.
fn said(more: Value) -> Value {
    let table = serde_json::to_value(table()).unwrap();
    let mut files = table["mira"]["files"].clone();
    for (n, f) in files.as_array_mut().unwrap().iter_mut().enumerate() {
        f["used"] = json!(true);
        f["sent_as"] = json!(["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Audio 1>"][n]);
    }
    let mut name = json!({"name": "mira", "id": table["mira"]["id"], "version": 2, "kind": "character", "files": files, "sent": "files"});
    for (key, value) in more.as_object().unwrap() {
        name[key] = value.clone();
    }
    name
}

fn report(name: Value, takes: Value) -> AssetReport {
    let refs: Vec<Value> = (name["files"].as_array().unwrap().iter())
        .filter(|f| f["used"] == json!(true))
        .map(|f| json!({"kind": f["kind"], "sent_as": f["sent_as"], "name": "mira", "label": f["label"]}))
        .collect();
    let refs = if takes == json!([]) { Vec::new() } else { refs };
    let prompt = json!({"scope": "root", "node": "n", "port": "text", "path": "n", "written_in": [], "text": "", "sent": "",
        "names": [name], "references": refs, "model": "MiniMax H3", "takes": takes, "takes_in_all": 12});
    serde_json::from_value(json!({"prompts": [prompt]})).unwrap()
}

fn h3() -> Value {
    json!([{"kind": "picture", "most": 9}, {"kind": "video", "most": 3}, {"kind": "sound", "most": 3}])
}

fn shown(text: &str, report: Option<&AssetReport>) -> Option<Rc<Names>> {
    let table = table();
    let known = graft_graph::assets::known(&table);
    let library = KnownNames::new([("mira", ["face"]), ("harbour", ["day"]), ("lantern", ["on"])]);
    let from = Source { table: &table, known: &known, report, settled: true, folder: None, library: Some(&library) };
    names_of(text, &Scope::Root, &at(), &from, None)
}

fn one(more: Value, takes: Value) -> Chip {
    let r = report(said(more), takes);
    shown("@mira walks", Some(&r)).unwrap().chips[0].clone()
}

#[test]
fn a_name_that_is_sent_says_how() {
    let r = report(said(json!({})), h3());
    let names = shown("@mira walks, mail ann@mira.example, @mira.face", Some(&r)).unwrap();
    assert_eq!(names.chips.len(), 1);
    let chip = &names.chips[0];
    assert_eq!(chip.line, "3 pictures, voice · Picture 1 to 3, Audio 1");
    assert_eq!((chip.sign, chip.ways.len()), (Sign::None, 0));
    assert_eq!(names.count.as_deref(), Some("4 of 12 references"));
    assert_eq!(limits(names.gets.as_ref().unwrap()), "MiniMax H3: up to 9 pictures, 3 videos, 3 sounds, 12 in all. 4 are sent.");
}

/// A card painted from afar has only its chips to know the names by.
#[test]
fn the_names_in_a_line_are_marked() {
    let r = report(said(json!({})), h3());
    let names = shown("@mira walks, @mira.face", Some(&r)).unwrap();
    let marked = |line: &str| -> Vec<String> { names.highlights(line).into_iter().map(|(at, _)| line[at].to_owned()).collect() };
    assert_eq!(marked("walks, @Mira.face and @mira, mail ann@mira.example"), ["@Mira.face", "@mira"]);
    assert!(marked("walks @tom").is_empty());
}

/// Each state of N2.7 has its own words, sign and way out.
#[test]
fn every_state_says_itself() {
    let note = |code: &str, message: &str, stops: bool| json!([{"code": code, "message": message, "stops": stops}]);
    let missing = one(json!({"sent": "nothing", "notes": note("asset.missing", "@mira is not on this PC. Import it.", true)}), h3());
    assert_eq!((missing.line.as_ref(), missing.sign), ("Not on this PC. The run cannot start.", Sign::Stops));
    assert_eq!(missing.ways, [Way::Import, Way::Choose, Way::Plain]);

    let words = one(json!({"sent": "description"}), json!([]));
    assert_eq!((words.line.as_ref(), words.sign), ("MiniMax H3 reads words only: its description is used", Sign::Words));

    let none = one(json!({"sent": "nothing", "notes": note("asset.no_references", "Z reads words only, and @mira has no description. Add one.", true)}), json!([]));
    assert_eq!((none.line.as_ref(), none.sign), ("MiniMax H3 reads words only, and there is no description", Sign::Cannot));
    assert_eq!(none.ways, [Way::Describe, Way::Plain]);

    let mut files = said(json!({}))["files"].clone();
    files[2]["used"] = json!(false);
    files[2].as_object_mut().unwrap().remove("sent_as");
    let fewer = one(json!({"files": files, "notes": note("asset.too_many", "", false)}), json!([{"kind": "picture", "most": 2}, {"kind": "sound", "most": 1}]));
    assert_eq!((fewer.line.as_ref(), fewer.sign), ("2 of 3 pictures: this model takes 2 pictures", Sign::Fewer));

    let old = one(json!({"newer": 4}), h3());
    assert_eq!((old.line.as_ref(), old.sign), ("Version 2 of 4 · Picture 1 to 3, Audio 1", Sign::Earlier));
    assert_eq!(old.ways, [Way::Version(4)]);

    let called = one(json!({"now_called": "old_mira"}), h3());
    assert_eq!((called.line.as_ref(), called.sign), ("Now called @old_mira · Picture 1 to 3, Audio 1", Sign::Renamed));

    let drawn = one(json!({"one_of": true}), h3());
    assert_eq!((drawn.line.as_ref(), drawn.sign), ("one of these is drawn", Sign::OneOf));

    let brought = one(json!({"from_workflow": true}), h3());
    assert_eq!((brought.sign, brought.ways), (Sign::Brought, vec![Way::Keep]));
}

#[test]
fn files_and_a_lora_have_a_tick_each() {
    let lora = |used: bool| json!({"loras": [{"name": "mira_look", "sha256": "9".repeat(64), "strength": 0.8, "used": used}]});
    let both = one(lora(true), h3());
    assert_eq!((both.line.as_ref(), both.sign), ("3 pictures, voice · Picture 1 to 3, Audio 1 ✓ · LoRA ✓", Sign::None));
    // One for another family stays out, and nothing is said of it here.
    assert_eq!(one(lora(false), h3()).line, "3 pictures, voice · Picture 1 to 3, Audio 1");
}

#[test]
fn places_are_counted_together() {
    let of = |labels: &[&str]| places(labels.iter().copied());
    assert_eq!(of(&["<Picture 4>", "<Picture 5>"]), "Picture 4, 5");
    assert_eq!(of(&["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Audio 1>"]), "Picture 1 to 3, Audio 1");
    assert_eq!(of(&["image 1", "image 3", "image 4"]), "image 1, 3, 4");
    assert_eq!(of(&["@Image1"]), "Image 1");
    assert_eq!(of(&[]), "");
}

#[test]
fn nearly_a_name_is_asked_about() {
    let names = shown("a @lantrn in the rain", None).unwrap();
    assert_eq!(names.meant.as_ref().unwrap().label(), "Did you mean @lantern?");
    assert!(shown("mail ann@lantrn.example", None).is_none());
    assert!(shown("a @photographer", None).is_none());
}

/// Chips never lie over each other or leave the card, however narrow it is.
#[test]
fn the_parts_have_room() {
    let r = report(said(json!({"newer": 4})), h3());
    let names = shown("@mira at the @harbour with a @lantrn", Some(&r)).unwrap();
    for width in [180.0, 260.0, 420.0, 900.0] {
        let (parts, height) = layout(&names, width);
        assert_eq!(parts.len(), 6);
        for (n, (_, a)) in parts.iter().enumerate() {
            assert!(a.left() >= 0.0 && a.right() <= width + 0.01 && a.bottom() <= height + 0.01, "{width}: {a:?}");
            assert!(a.size.height >= 26.0);
            for (_, b) in &parts[n + 1..] {
                assert!(!a.intersects(b), "{width}: {a:?} {b:?}");
            }
        }
    }
}
