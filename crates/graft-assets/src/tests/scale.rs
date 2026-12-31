//! Thousands of assets, and the scan of saved workflows.

use super::*;
use crate::uses::WorkflowScan;
use std::time::Instant;

#[test]
fn five_thousand_assets_are_ready_and_searched_at_once() {
    let h = Home::new("scale");
    let lib = h.open();
    let a = lib.add(new("a0", vec![h.text("a.txt")])).unwrap().asset;
    for i in 1..5000 {
        let mut b = a.clone();
        b.id = crate::ops::new_id();
        b.name = format!("asset_{i}");
        b.tags = vec![format!("tag {}", i % 40)];
        b.versions[0].description = format!(
            "a long description of number {i}, {}",
            "with many words ".repeat(12)
        );
        let path = lib.layout.items().join(format!("{}.json", b.id));
        fs::write(path, serde_json::to_vec_pretty(&b).unwrap()).unwrap();
    }
    // The goals are for the program people get; a test build and a busy machine get ten times that.
    let slack = 10;
    let start = Instant::now();
    let lib = h.open();
    let load = start.elapsed();
    assert_eq!(lib.list(&AssetQuery::default()).unwrap().total, 5000);
    let q = AssetQuery {
        text: "many number 4321".into(),
        limit: Some(60),
        ..AssetQuery::default()
    };
    let start = Instant::now();
    let found = lib.list(&q).unwrap();
    let search = start.elapsed();
    assert_eq!(found.total, 1);
    let q = AssetQuery {
        text: "words".into(),
        ..q
    };
    let start = Instant::now();
    assert_eq!(lib.list(&q).unwrap().total, 4999);
    let most = start.elapsed();
    let start = Instant::now();
    edit(&lib, &a, describe("one of many"));
    let write = start.elapsed();
    println!(
        "5,000 assets: loaded in {load:?}, a search {search:?}, one that finds nearly all {most:?}, one Save {write:?}"
    );
    assert!(load < Duration::from_secs(slack));
    assert!(search.max(most) < Duration::from_millis(16 * slack));
}

#[test]
fn saved_workflows_that_use_an_asset_are_found() {
    let h = Home::new("uses");
    let id = crate::ops::new_id();
    let dir = h.0.join("workflows");
    fs::create_dir_all(dir.join("films")).unwrap();
    let doc = |v: u32| {
        format!(
            r#"{{"format": "graft.graph", "nodes": {{}}, "assets": {{"mira": {{"id": "{id}", "version": {v}, "kind": "character", "files": []}}}}}}"#
        )
    };
    fs::write(dir.join("films/rain.graft"), doc(3)).unwrap();
    fs::write(dir.join("other.graft"), r#"{"nodes": {}}"#).unwrap();
    fs::write(dir.join("broken.graft"), "{").unwrap();
    fs::write(dir.join("notes.txt"), doc(9)).unwrap();
    let kept = h.0.join("scan.json");
    let scan = WorkflowScan::new(kept.clone());
    let folders = [dir.clone()];
    let uses = scan.used_by(&id, &folders);
    assert_eq!(uses.len(), 1);
    assert_eq!((uses[0].title.as_str(), uses[0].version), ("rain", 3));
    // Kept between starts, and read again only where something changed.
    let scan = WorkflowScan::new(kept);
    fs::write(dir.join("films/rain.graft"), doc(14)).unwrap();
    assert_eq!(scan.used_by(&id, &folders)[0].version, 14);
    fs::remove_file(dir.join("films/rain.graft")).unwrap();
    assert!(scan.used_by(&id, &folders).is_empty());
}
