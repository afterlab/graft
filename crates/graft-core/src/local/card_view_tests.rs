//! What a window said of its cards holds as long as the nodes are as it drew them.

use crate::{CardView, Config, DocSource, EngineApi, LocalEngine, ScopeView};
use graft_graph::{EditOp, GraphDoc, Origin, Scope, Transaction};
use graft_types::NodeId;
use serde_json::json;

#[tokio::test(flavor = "multi_thread")]
async fn a_size_counts_until_its_node_changes() {
    let dir = std::env::temp_dir().join(format!("graft-cards-{}", std::process::id()));
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, false).unwrap();
    let text = |t: &str| json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": t}}});
    let graph = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": {"a": text("one"), "b": text("two")}});
    let graph = GraphDoc::load(&graph.to_string()).unwrap();
    let doc = engine
        .open_document(DocSource::Json { graph })
        .await
        .unwrap();
    assert!(engine.card_views(doc.clone()).await.unwrap().0.is_empty());
    let (_, drawn) = engine.get_graph(doc.clone()).await.unwrap();
    let card = |h| CardView {
        size: Some([275.0, h]),
        down: 75.0,
        picture: None,
    };
    let cards = [("a", 300.0), ("b", 500.0)].map(|(id, h)| (NodeId::new(id), card(h)));
    let view = ScopeView {
        nodes: cards.into(),
        ..ScopeView::default()
    };
    engine.set_card_views(&doc, &Scope::Root, drawn.into(), view);
    let now = engine.card_views(doc.clone()).await.unwrap().0;
    assert_eq!(now["root"].nodes[&NodeId::new("b")].down, 75.0);
    let ops = [
        json!({"op": "set_input", "scope": "root", "to": "a:value", "value": "longer"}),
        json!({"op": "move_nodes", "scope": "root", "ids": ["b"], "delta": [50, 0]}),
    ];
    let tx = Transaction {
        ops: ops
            .map(|o| serde_json::from_value::<EditOp>(o).unwrap())
            .into(),
        label: None,
        coalesce: None,
    };
    engine
        .edit_graph(doc.clone(), tx, None, Origin::System)
        .await
        .unwrap();
    let now = engine.card_views(doc.clone()).await.unwrap().0;
    let size = |id: &str| now["root"].nodes[&NodeId::new(id)].size;
    assert_eq!((size("a"), size("b")), (None, Some([275.0, 500.0])));
    // Where it was drawn counts for the arrangement it was drawn with.
    assert_eq!(now["root"].nodes[&NodeId::new("b")].down, 0.0);
    EngineApi::close_document(&*engine, doc.clone())
        .await
        .unwrap();
    assert!(engine.card_views(doc).await.is_err());
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
