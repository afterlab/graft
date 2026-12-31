use super::*;
use serde_json::json;

fn view(files: serde_json::Value) -> AssetView {
    let binding = json!({"id": format!("as_{}", "1".repeat(32)), "version": 3, "kind": "character", "files": files});
    AssetView::new("mira", &serde_json::from_value(binding).unwrap(), "", None)
}

fn mira() -> AssetView {
    let file = |label: &str, kind: &str| json!({"label": label, "kind": kind, "sha256": "f".repeat(64)});
    view(json!([file("face", "picture"), file("side", "picture"), file("full", "picture"), file("voice", "sound")]))
}

#[test]
fn it_says_what_it_is() {
    let mira = mira();
    assert_eq!(mira.about(), "Character · 4 files · version 3");
    assert_eq!(mira.holds, "3 pictures and a voice");
    assert_eq!(AssetView { missing: true, ..mira.clone() }.lost(), "Character, 3 pictures and a voice, version 3");
    assert_eq!(AssetView { newer: Some(5), ..mira }.about(), "Character · 4 files · version 3 of 5");
}

#[test]
fn it_helps_where_something_is_wrong() {
    let acts = |view: &AssetView| -> Vec<Way> {
        let (parts, _) = layout(Some(view), 240.0);
        parts.into_iter().filter_map(|(p, _)| if let Part::Press(way) = p { Some(way) } else { None }).collect()
    };
    let mira = mira();
    assert!(acts(&mira).is_empty());
    assert_eq!(acts(&AssetView { missing: true, ..mira.clone() }), [Way::Import, Way::Choose]);
    assert_eq!(acts(&AssetView { newer: Some(5), now_called: Some("ann".into()), ..mira.clone() }), [Way::NewName("ann".into()), Way::Version(5)]);
    assert_eq!(acts(&AssetView { brought: true, ..mira }), [Way::Keep]);
}
