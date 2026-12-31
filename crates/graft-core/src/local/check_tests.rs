use super::*;
use crate::Config;
use serde_json::{Value, json};

struct Home(std::path::PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn check(engine: &LocalEngine, nodes: Value) -> RunCheck {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "check", "nodes": nodes});
    let graph = serde_json::from_value(graph).unwrap();
    let source = GraphSource::Graph { graph };
    engine.handle().block_on(engine.check_run(&source)).unwrap()
}

#[test]
fn it_says_whether_runs_differ() {
    let dir = std::env::temp_dir().join(format!("graft-check-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let home = Home(dir);
    let config = Config {
        data_dir: home.0.join("data"),
        outputs_dir: home.0.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let text = |seed: Value| {
        json!({
            "words": {"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "{a|b|c|d}"}, "seed": {"value": seed}}},
            "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:text"}}}
        })
    };
    let varies = |mode: &str| check(&engine, text(json!({"mode": mode, "value": 7}))).varies;
    assert_eq!(varies("random"), Some(true));
    assert_eq!(varies("increment"), Some(true));
    assert_eq!(varies("fixed"), Some(false));
    // A seed that reaches no output varies nothing that is made.
    let mut nodes = text(json!({"mode": "random", "value": 7}));
    nodes["show"]["inputs"]["text"] = json!({"value": "the same"});
    assert_eq!(check(&engine, nodes).varies, Some(false));
    // A site may answer something else each time.
    let ask = json!({"ask": {"type": "graft.std@1.0/HttpRequest", "inputs": {
        "url": {"value": "http://127.0.0.1:9"}, "method": {"value": "GET"}, "body": {"value": "none"}}}});
    assert_eq!(check(&engine, ask).varies, None);
    // Nothing was queued and no seed has moved on.
    assert!(engine.runtime().jobs().is_empty());

    let gone = check(
        &engine,
        json!({"x": {"type": "graft.std@1.0/NoSuchNode", "inputs": {}}}),
    );
    assert!(gone.varies.is_none() && !gone.diagnostics.0.is_empty());
}
