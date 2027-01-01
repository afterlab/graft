use super::{Found, Row, find, set};
use gpui_kit::TestAppContext;
use graft_types::{Asset, AssetSummary};
use serde_json::json;
use std::time::Instant;

pub(crate) fn asset(
    n: usize,
    name: &str,
    kind: &str,
    labels: &[&str],
    used: Option<&str>,
) -> AssetSummary {
    let files: Vec<_> = (labels.iter().enumerate())
        .map(|(i, l)| json!({"label": l, "kind": if *l == "voice" { "sound" } else { "picture" }, "sha256": format!("{n}-{i}"), "bytes": 9, "mime": "x/x", "name": format!("{l}.bin")}))
        .collect();
    let asset: Asset = serde_json::from_value(json!({
        "format": "graft.asset", "version": 1, "id": format!("as_{n}"), "rev": 1, "name": name, "kind": kind, "made": "2026-12-01T00:00:00Z",
        "changed": "", "used": used, "current": 1, "versions": [{"n": 1, "made": "", "files": files}]
    }))
    .expect("an asset");
    AssetSummary::from(&asset)
}

fn texts(found: &Found) -> Vec<String> {
    found.rows.iter().map(Row::text).collect()
}

#[gpui_kit::test]
fn what_is_written_finds_the_right_ones(cx: &mut TestAppContext) {
    cx.update(|cx| {
        let used = Some("2026-12-30T00:00:00Z");
        set(
            vec![
                asset(1, "red_kettle", "object", &["front", "side"], used),
                asset(2, "mira", "character", &["face", "body", "voice"], used),
                asset(3, "rain_on_tin", "sound", &["voice"], None),
                asset(4, "tired_man", "character", &["face"], None),
                asset(5, "Ärger", "style", &["one"], None),
                asset(6, "mira_2", "character", &["face"], None),
            ],
            cx,
        );
        let all = find("", cx);
        assert_eq!(all.recent, 2);
        assert_eq!(texts(&all)[..3], ["@red_kettle", "@mira", "@mira"]);
        assert_eq!((all.rows.len(), all.note()), (8, "6 assets".into()));
        assert_eq!(texts(&find("r", cx))[..2], ["@rain_on_tin", "@red_kettle"]);
        assert_eq!(texts(&find("KET", cx)), ["@red_kettle"]);
        assert_eq!(
            find("r", cx).note(),
            format!("{} assets for “r”", find("r", cx).rows.len())
        );
        assert_eq!(texts(&find("ärg", cx)), ["@Ärger"]);
        // The type and the labels answer too, after the names.
        assert_eq!(texts(&find("charac", cx)).len(), 3);
        // A name written in full comes first, whatever was highlighted before.
        assert_eq!(texts(&find("mira", cx)), ["@mira", "@mira_2"]);
        assert!(!find("mira", cx).done() && find("mira_2", cx).done());
        // Its files.
        let files = find("mira.", cx);
        assert_eq!(texts(&files), ["@mira.face", "@mira.body", "@mira.voice"]);
        assert!(files.may_end_here());
        assert_eq!(texts(&find("mira.b", cx)), ["@mira.body"]);
        assert!(find("mira.body", cx).done());
        assert!(find("nobody.b", cx).rows.is_empty() && find("xyz", cx).rows.is_empty());
    });
}

/// Finding and making the rows of 5,000 assets.
#[gpui_kit::test]
fn thousands_are_found_at_once(cx: &mut TestAppContext) {
    cx.update(|cx| {
        let all =
            (0..5000).map(|n| asset(n, &format!("thing_{n}"), "object", &["one", "two"], None));
        set(all.collect(), cx);
        let time = |query: &str| {
            let took = (0..5).map(|_| {
                let began = Instant::now();
                let n = find(query, cx).items().len();
                (began.elapsed(), n)
            });
            took.min().expect("a time")
        };
        let (open, typed) = (time(""), time("thing_4"));
        eprintln!("5000 assets: all {:?}, \"thing_4\" {:?}", open.0, typed.0);
        assert_eq!((open.1, typed.1), (5000, 1111));
        assert!(
            open.0.as_millis() < 50 && typed.0.as_millis() < 50,
            "{open:?} {typed:?}"
        );
    });
}
