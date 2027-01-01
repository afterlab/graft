//! What the server writes to the log: which tool, how long, how much and how it ended, and nothing of the user's work.

mod common;

use common::Agent;
use serde_json::json;
use std::{
    io::Write,
    sync::{Arc, Mutex},
};
use tracing_subscriber::{filter::LevelFilter, fmt, layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Clone, Default)]
struct Kept(Arc<Mutex<Vec<u8>>>);

impl Write for Kept {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend(b);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_log_tells_of_calls_and_not_of_the_work() {
    let kept = Kept::default();
    let to = kept.clone();
    let lines = fmt::layer()
        .with_ansi(false)
        .with_writer(move || to.clone());
    let only =
        tracing_subscriber::filter::Targets::new().with_target("graft_mcp", LevelFilter::TRACE);
    tracing_subscriber::registry().with(only).with(lines).init();
    let mut agent = Agent::connect("log").await;
    agent
        .ok("open_graph", json!({"new_title": "Secret film"}))
        .await;
    let node = json!({"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText", "title": "Secret film", "inputs": {"text": {"value": "Secret film"}}});
    agent.ok("edit_graph", json!({"ops": [node]})).await;
    agent.ok("get_graph", json!({})).await;
    for (tool, args) in [
        ("open_graph", json!({"path": "/Secret film/a.graft"})),
        ("edit_graph", json!({"ops": [{"op": "Secret film"}]})),
        (
            "edit_graph",
            json!({"ops": [{"op": "remove_nodes", "ids": ["secret_film"]}]}),
        ),
    ] {
        assert!(agent.call(tool, args).await.0, "{tool}");
    }
    let said = String::from_utf8(kept.0.lock().unwrap().clone()).unwrap();
    let calls: Vec<&str> = said.lines().filter(|l| l.contains("tool call")).collect();
    assert_eq!(calls.len(), 6, "{said}");
    for part in [
        "tool=\"get_graph\"",
        "ms=",
        "asked=2",
        "answered=",
        "code=\"ok\"",
    ] {
        assert!(calls[2].contains(part), "{part}: {}", calls[2]);
    }
    assert!(
        calls[4].contains("code=\"refused\"") && calls[5].contains("code=\"edit\""),
        "{said}"
    );
    assert!(!said.to_lowercase().contains("secret"), "{said}");
}
