//! The list of recipe tools reads only the open workflows that are recipes, and each of them once.

use graft_core::{
    Config, DocId, DocSource, EngineApi, LocalEngine,
    graph::{GraphDoc, Origin, Transaction},
};
use graft_ipc::{IpcEngine, IpcServer};
use graft_mcp::GraftMcp;
use rmcp::ServiceExt;
use serde_json::{Value, json};
use std::{
    io::Write,
    sync::{Arc, Mutex},
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing_subscriber::{filter::LevelFilter, fmt, layer::SubscriberExt, util::SubscriberInitExt};

/// What the engine writes down of the calls that reach it.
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

impl Kept {
    /// How many workflows were read since the last call.
    fn reads(&self) -> usize {
        let text = std::mem::take(&mut *self.0.lock().unwrap());
        let text = String::from_utf8(text).unwrap();
        text.matches("ipc: get_graph ->").count()
    }
}

fn workflow(n: usize, recipe: bool) -> GraphDoc {
    let mut graph = serde_json::to_value(GraphDoc::new(format!("film {n}"))).unwrap();
    graph["nodes"] = json!({"show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "hello"}}}});
    graph["interface"] = json!({"inputs": [{"name": "words", "type": "String", "default": "hello", "bind": ["show:text"]}], "outputs": []});
    if recipe {
        graph["meta"]["recipe"] = meta(n);
    }
    GraphDoc::load(&graph.to_string()).unwrap()
}

fn meta(n: usize) -> Value {
    json!({"slug": format!("film_{n}"), "description": "", "publish": true})
}

#[tokio::test(flavor = "multi_thread")]
async fn only_recipes_are_read_and_once() {
    let kept = Kept::default();
    let to = kept.clone();
    let lines = fmt::layer()
        .with_ansi(false)
        .with_writer(move || to.clone());
    let only =
        tracing_subscriber::filter::Targets::new().with_target("graft_ipc", LevelFilter::DEBUG);
    tracing_subscriber::registry().with(only).with(lines).init();

    let dir = std::env::temp_dir().join(format!("gr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let data = dir.join("data");
    let config = Config {
        data_dir: data.clone(),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, false).unwrap();
    let mut docs: Vec<DocId> = Vec::new();
    for n in 0..10 {
        let graph = workflow(n, n == 3);
        docs.push(
            engine
                .open_document(DocSource::Json { graph })
                .await
                .unwrap(),
        );
    }
    let server = IpcServer::serve(engine.clone(), data.clone())
        .await
        .unwrap();
    let app = IpcEngine::connect(&data, "graft mcp").await.unwrap();
    let app = app.expect("the app listens");

    let (ours, theirs) = tokio::io::duplex(1 << 22);
    tokio::spawn(async move {
        let server = GraftMcp::new(Arc::new(app), true)
            .serve(theirs)
            .await
            .unwrap();
        let _ = server.waiting().await;
    });
    let (read, mut write) = tokio::io::split(ours);
    let mut read = BufReader::new(read).lines();
    let mut id = 0;
    let mut ask = async |method: &str, params: Value| {
        id += 1;
        let ask = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let mut lines = format!("{ask}\n");
        if method == "initialize" {
            let ready = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
            lines += &format!("{ready}\n");
        }
        write.write_all(lines.as_bytes()).await.unwrap();
        loop {
            let line = read.next_line().await.unwrap().expect("an answer");
            let mut v: Value = serde_json::from_str(&line).unwrap();
            if v["id"] == json!(id) {
                return v["result"].take();
            }
        }
    };
    let hello = json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "a", "version": "1"}});
    ask("initialize", hello).await;
    let recipes = |list: Value| -> Vec<String> {
        let all = list["tools"].as_array().unwrap().iter();
        let names = all.filter_map(|t| t["name"].as_str());
        let names = names.filter(|n| n.starts_with("recipe_"));
        names.map(str::to_owned).collect()
    };
    assert_eq!(
        recipes(ask("tools/list", json!({})).await),
        ["recipe_film_3"]
    );
    assert_eq!(kept.reads(), 1, "one of ten is a recipe");
    assert_eq!(
        recipes(ask("tools/list", json!({})).await),
        ["recipe_film_3"]
    );
    assert_eq!(kept.reads(), 0, "nothing has changed");

    // The list says which are recipes.
    let named = json!({"name": "list_documents", "arguments": {}});
    let told = ask("tools/call", named).await;
    let told: Value = serde_json::from_str(told["content"][0]["text"].as_str().unwrap()).unwrap();
    let marks: Vec<bool> = (told.as_array().unwrap().iter())
        .map(|d| d["recipe"] == json!(true))
        .collect();
    assert_eq!(marks.iter().filter(|m| **m).count(), 1, "{told}");

    // One that becomes a recipe is read; an edit of one that is none is not.
    let mut title = serde_json::to_value(&workflow(5, false).meta).unwrap();
    for (doc, recipe) in [(&docs[4], false), (&docs[5], true)] {
        if recipe {
            title["recipe"] = meta(5);
        }
        let op = json!({"op": "set_meta", "meta": title});
        let tx = Transaction {
            ops: vec![serde_json::from_value(op).unwrap()],
            ..Transaction::default()
        };
        let done = engine.edit_graph(doc.clone(), tx, None, Origin::Ui).await;
        done.unwrap();
    }
    let both = ["recipe_film_3", "recipe_film_5"];
    assert_eq!(recipes(ask("tools/list", json!({})).await), both);
    assert_eq!(recipes(ask("tools/list", json!({})).await), both);
    assert_eq!(kept.reads(), 1, "the one that changed");
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}
