//! Preparing a workflow from the question to "ready", with a file server on this PC and files of a few bytes.

#[path = "alone_tests.rs"]
mod alone;
#[path = "cards_tests.rs"]
mod cards;
#[path = "shelf_tests.rs"]
mod shelf;

use super::*;
use crate::{
    Config, DocId, DocSource, EngineApi, EngineEvent, GraphSource, PrepareAction, PrepareFileState,
    PrepareHelp, PrepareRequest, PrepareState,
};
use graft_graph::{CoalesceKey, EditOp, GraphDoc, Transaction, TurnEdits};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    sync::{Arc, Condvar},
    time::{Duration, Instant},
};

/// In place of the keychain.
pub(super) fn token(data: &Path) -> Option<String> {
    std::fs::read_to_string(data.join("test-token")).ok()
}

/// A file server on this PC. A file can be held back after some bytes until `release`.
#[derive(Default)]
struct Files {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    held: Mutex<BTreeMap<String, usize>>,
    released: Condvar,
    /// Each request: the file and the byte it starts at.
    asked: Mutex<Vec<(String, usize)>>,
}

impl Files {
    fn serve() -> (Arc<Self>, String) {
        let files = Arc::new(Self::default());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("an address"));
        let me = files.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let me = me.clone();
                std::thread::spawn(move || drop(me.answer(stream)));
            }
        });
        (files, url)
    }

    fn answer(&self, mut stream: std::net::TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut first = String::new();
        reader.read_line(&mut first)?;
        let path = first.split(' ').nth(1).unwrap_or_default().to_owned();
        let name = path.rsplit('/').next().unwrap_or_default().to_owned();
        let mut from = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            let line = line.to_ascii_lowercase();
            if let Some(v) = line.trim().strip_prefix("range: bytes=") {
                from = v.trim_end_matches('-').parse().unwrap_or(0);
            }
        }
        lock(&self.asked).push((name.clone(), from));
        let Some(body) = lock(&self.files).get(&name).cloned() else {
            return stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        };
        let rest = &body[from..];
        let status = if from > 0 {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        let len = rest.len();
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        )?;
        let at = lock(&self.held)
            .get(&name)
            .map_or(len, |at| at.saturating_sub(from));
        stream.write_all(&rest[..at])?;
        stream.flush()?;
        let mut held = lock(&self.held);
        while held.contains_key(&name) {
            held = self.released.wait(held).expect("the lock");
        }
        drop(held);
        stream.write_all(&rest[at..])
    }

    fn hold(&self, name: &str, at: usize) {
        lock(&self.held).insert(name.to_owned(), at);
    }

    fn release(&self) {
        lock(&self.held).clear();
        self.released.notify_all();
    }
}

/// A small safetensors file that differs by name.
fn weights(name: &str, len: usize) -> Vec<u8> {
    let json = format!(r#"{{"{name}":{{"dtype":"U8","shape":[{len}],"data_offsets":[0,{len}]}}}}"#);
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(json.as_bytes());
    out.extend((0..len).map(|i| (i * 31 % 251) as u8));
    out
}

struct Home {
    dir: PathBuf,
    files: Arc<Files>,
    models: Vec<Value>,
}

impl Drop for Home {
    fn drop(&mut self) {
        self.files.release();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const GIB: u64 = 1 << 30;

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-prepare-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("a folder");
        let (files, url) = Files::serve();
        std::fs::write(
            dir.join("data/network.toml"),
            format!("hf_endpoint = \"{url}\"\n"),
        )
        .expect("settings");
        Self {
            dir,
            files,
            models: Vec::new(),
        }
    }

    /// Declares a model of `len` bytes and puts it on the server.
    fn model(&mut self, id: &str, kind: &str, arch: &str, len: usize, extra: Value) -> &mut Self {
        let body = weights(id, len);
        let file = format!("{id}.safetensors");
        let mut m = json!({
            "id": id, "title": format!("The {id}"), "kind": kind, "arch": arch,
            "source": {"type": "hugging_face", "repo": "test/files", "revision": "c0"},
            "files": [{"path": file, "size": body.len(), "sha256": graft_types::fs_util::hex(&Sha256::digest(&body))}],
            "license": {"name": "apache-2.0"}
        });
        for (k, v) in extra.as_object().expect("an object") {
            m[k] = v.clone();
        }
        self.models.push(m);
        lock(&self.files.files).insert(file, body);
        self
    }

    fn pack(&self, change: impl FnOnce(&mut Value)) {
        let input = |name: &str, kind: &str| json!({"name": name, "ty": format!("ModelFile<{kind}>"), "widget": {"model": {"kind": kind, "arch": "net"}}});
        let rust = json!([{"worker": "rust", "entry": "none"}]);
        let mut m = json!({
            "manifest_version": 1, "name": "test.pack", "version": "0.1.0", "title": "Test", "license": "", "sdk": ">=0.1, <0.2",
            "nodes": [
                {"id": "Load", "version": "1.0", "title": "Load the net", "category": "t", "inputs": [input("file", "diffusion_model")],
                    "outputs": [{"name": "model", "ty": "String"}], "implementations": rust},
                {"id": "Decode", "version": "1.0", "title": "Decode", "category": "t", "output_node": true,
                    "inputs": [{"name": "model", "ty": "String"}, input("vae", "vae")], "outputs": [], "implementations": rust},
                {"id": "Style", "version": "1.0", "title": "Style", "category": "t",
                    "inputs": [{"name": "model", "ty": "String"}, input("lora", "lora")],
                    "outputs": [{"name": "model", "ty": "String"}], "implementations": rust}
            ],
            "models": self.models, "manifest_hash": ""
        });
        change(&mut m);
        let dir = self.dir.join("packs/test.pack");
        std::fs::create_dir_all(&dir).expect("a folder");
        std::fs::write(dir.join("graft-plugin.json"), m.to_string()).expect("a manifest");
    }

    fn config(&self) -> Config {
        Config {
            data_dir: self.dir.join("data"),
            network_file: Some(self.dir.join("data/network.toml")),
            outputs_dir: self.dir.join("outputs"),
            plugin_dirs: vec![self.dir.join("packs")],
            uv: Some(self.dir.join("no-uv")),
            ..Config::defaults()
        }
    }

    async fn engine(&self) -> Arc<LocalEngine> {
        if !self.dir.join("packs").is_dir() {
            self.pack(|_| {});
        }
        let engine = LocalEngine::start(self.config(), false).expect("an engine");
        engine.know_room().await;
        engine.models().set_room(Room {
            card: Some(("NVIDIA GeForce RTX 4090".into(), 24 * GIB)),
            ram: Some(64 * GIB),
            token: false,
        });
        engine
    }

    fn installed(&self, id: &str) -> bool {
        let dir = self.dir.join("data/models");
        ["diffusion_model", "vae", "lora"].iter().any(|kind| {
            dir.join(format!("{kind}/test.pack/{id}.safetensors"))
                .is_file()
        })
    }
}

fn open(name: &str, kind: &str) -> Value {
    json!({"value": {"name": name, "kind": kind, "arch": "net"}})
}

/// A net with a slot for its file, and a decoder whose VAE input nobody set.
fn graph(extra: Value) -> GraphDoc {
    let mut g = json!({
        "format": "graft.graph", "version": 1, "id": "0193c6a8-4b1e-7c3a-9d2f-1f6e0c9b7a10", "meta": {"title": "Test video"},
        "nodes": {
            "n_load": {"type": "test.pack@1.0/Load", "inputs": {"file": open("*", "diffusion_model")}},
            "n_out": {"type": "test.pack@1.0/Decode", "inputs": {"model": {"from": "n_load:model"}}}
        }
    });
    for (id, node) in extra.as_object().expect("an object") {
        g["nodes"][id] = node.clone();
    }
    GraphDoc::load(&g.to_string()).expect("a graph")
}

fn request(doc: &DocId) -> PrepareRequest {
    PrepareRequest {
        source: GraphSource::Doc { doc: doc.clone() },
        origin: Origin::Mcp {
            client: "assistant".into(),
        },
        skip: Vec::new(),
        instead: Vec::new(),
        then_run: false,
        turn: None,
        approvals: Vec::new(),
        asked: false,
        card: None,
    }
}

/// The window's own click: nothing is asked.
fn clicked(doc: &DocId) -> PrepareRequest {
    PrepareRequest {
        origin: Origin::Ui,
        asked: true,
        ..request(doc)
    }
}

fn opened(engine: &LocalEngine, graph: GraphDoc) -> DocId {
    engine.open(DocSource::Json { graph }).expect("a document")
}

async fn until<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "{what} did not happen"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Graft closes in the middle of a download: the server sends the rest only once the download was told to stop, or it
/// could all be here before that.
async fn close_halfway(engine: Arc<LocalEngine>, files: &Files) {
    let closing = engine.clone();
    let closed = tokio::spawn(async move { closing.shutdown().await });
    until("the download to be told", || {
        engine.transfers.stopping().then_some(())
    })
    .await;
    files.release();
    closed.await.expect("closed");
}

async fn over(engine: &LocalEngine, id: &str) -> Preparation {
    let all = || engine.preparations();
    until("the end", || {
        all().into_iter().find(|p| p.id == id && p.state.is_over())
    })
    .await
}

/// The question, once it is there.
async fn question(engine: &LocalEngine) -> (String, PreparePlan) {
    let q = until("the question", || {
        engine.pending_approvals().into_iter().next()
    })
    .await;
    let plan = PreparePlan::asked(&q).expect("the plan is in the question");
    (q.id, plan)
}

fn held(engine: &LocalEngine, doc: &DocId, node: &str, port: &str) -> Option<String> {
    let (_, g) = engine.graph_of(doc).expect("the document");
    let v = serde_json::to_value(&g).expect("json");
    let name = &v["nodes"][node]["inputs"][port]["value"]["name"];
    name.as_str().map(str::to_owned)
}

const FILE: &str = "diffusion_model/test.pack/net.safetensors";
const VAE: &str = "vae/test.pack/decoder.safetensors";

fn two_files(home: &mut Home) {
    home.model("net", "diffusion_model", "net", 4000, json!({}))
        .model(
            "decoder",
            "vae",
            "net",
            300,
            json!({"license": {"name": "other", "note": "not for commercial use"}}),
        );
}

#[tokio::test(flavor = "multi_thread")]
async fn one_question_then_the_files_the_inputs_and_ready() {
    let mut home = Home::new("whole");
    two_files(&mut home);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    // The turn has changed something already; the files join that step.
    let turn = CoalesceKey::turn("t1");
    let renamed = Transaction {
        ops: vec![EditOp::SetNodeTitle {
            scope: Scope::Root,
            id: NodeId::new("n_load"),
            title: Some("My net".into()),
        }],
        label: None,
        coalesce: Some(turn.clone()),
    };
    let agent = request(&doc).origin;
    engine.edit(&doc, renamed, None, agent).expect("an edit");

    let dry = engine.prepare_plan(request(&doc)).await.expect("a plan");
    assert!(!dry.ready && dry.problems.is_empty(), "{dry:?}");
    assert!(engine.pending_approvals().is_empty() && lock(&home.files.asked).is_empty());

    let asking = engine.clone();
    let req = PrepareRequest {
        turn: Some("t1".into()),
        ..request(&doc)
    };
    let started = tokio::spawn(async move { asking.prepare(req).await });
    let (id, plan) = question(&engine).await;
    let rows: Vec<(&str, u64, &str)> = (plan.downloads.iter())
        .map(|d| (d.model.as_str(), d.bytes, d.source.as_str()))
        .collect();
    let size = |id: &str| lock(&home.files.files)[&format!("{id}.safetensors")].len() as u64;
    assert_eq!(
        rows,
        [
            ("net", size("net"), "huggingface.co/test/files"),
            ("decoder", size("decoder"), "huggingface.co/test/files")
        ]
    );
    assert_eq!(plan.download_bytes, size("net") + size("decoder"));
    assert_eq!(plan.downloads[0].inputs[0].title, "My net");
    assert_eq!(
        plan.downloads[1].license.as_ref().expect("a licence").note,
        "not for commercial use"
    );
    assert!(plan.free_bytes.is_some() && plan.blocked.is_none() && plan.python.is_none());
    assert_eq!(plan.title, "Test video");
    assert!(engine.answer_preparation(&id, Vec::new(), Vec::new()));

    let begun = started.await.expect("no panic").expect("it begins");
    let p = over(&engine, &begun.id).await;
    assert_eq!(
        (p.state, p.ready, p.done_bytes),
        (PrepareState::Done, true, plan.download_bytes),
        "{p:?}"
    );
    assert_eq!(p.problems, Vec::<String>::new());
    assert_eq!(held(&engine, &doc, "n_load", "file").as_deref(), Some(FILE));
    assert_eq!(held(&engine, &doc, "n_out", "vae").as_deref(), Some(VAE));

    // One step back takes the turn back whole.
    assert_eq!(engine.turn_edits(&doc, &turn), TurnEdits::Newest);
    engine
        .undo_turn(&doc, &turn)
        .expect("undo")
        .expect("a step");
    assert_eq!(engine.turn_edits(&doc, &turn), TurnEdits::Undone);
    assert_eq!(held(&engine, &doc, "n_load", "file").as_deref(), Some("*"));

    // What is here is found, and needs no question.
    let again = engine.prepare(request(&doc)).await.expect("nothing to ask");
    assert_eq!(
        (again.state, again.ready, again.files.len()),
        (PrepareState::Done, true, 0)
    );
    assert_eq!(held(&engine, &doc, "n_out", "vae").as_deref(), Some(VAE));
    let now = engine.prepare_plan(request(&doc)).await.expect("a plan");
    assert!(now.ready && now.downloads.is_empty(), "{now:?}");
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn not_now_changes_nothing() {
    let mut home = Home::new("no");
    two_files(&mut home);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let asking = engine.clone();
    let req = request(&doc);
    let started = tokio::spawn(async move { asking.prepare(req).await });
    let (id, _) = question(&engine).await;
    let no = ApprovalDecision::Denied { reason: None };
    assert!(engine.resolve_approval(&id, no));
    let said = started.await.expect("no panic").expect_err("a no");
    assert!(matches!(said, CoreError::Denied { .. }), "{said}");
    assert!(engine.preparations().is_empty() && lock(&home.files.asked).is_empty());
    assert_eq!(held(&engine, &doc, "n_load", "file").as_deref(), Some("*"));
    engine.shutdown().await;
}

/// An agent without a window has nobody to ask.
#[tokio::test(flavor = "multi_thread")]
async fn without_a_window_only_the_users_own_command_may() {
    let mut home = Home::new("headless");
    two_files(&mut home);
    home.pack(|_| {});
    let engine = LocalEngine::start(home.config(), true).expect("an engine");
    let doc = opened(&engine, graph(json!({})));
    let said = engine.prepare(request(&doc)).await.expect_err("denied");
    assert!(matches!(said, CoreError::Denied { .. }), "{said}");
    let grant = crate::ApprovalGrant {
        kind: crate::ApprovalKindTag::Download,
        subject: None,
    };
    let req = PrepareRequest {
        origin: Origin::Cli,
        approvals: vec![grant],
        ..request(&doc)
    };
    let p = engine.prepare(req).await.expect("granted");
    assert!(over(&engine, &p.id).await.ready);
    assert!(!home.dir.join("data/prepare.json").exists());
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_row_can_be_left_out_and_another_size_taken() {
    let mut home = Home::new("choice");
    two_files(&mut home);
    home.model("net-q4", "diffusion_model", "net", 90, json!({}));
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let asking = engine.clone();
    let req = request(&doc);
    let started = tokio::spawn(async move { asking.prepare(req).await });
    let (id, plan) = question(&engine).await;
    let net = &plan.downloads[0];
    assert_eq!(net.model, "net");
    assert_eq!(net.why, "the best that fits your RTX 4090 (24 GB)");
    assert_eq!(net.others.len(), 1);
    assert_eq!(
        (net.others[0].model.as_str(), net.others[0].why.as_str()),
        ("net-q4", "smaller, a little less exact")
    );
    let of = |m: &str| vec![("test.pack".to_owned(), m.to_owned())];
    assert!(engine.answer_preparation(&id, of("decoder"), of("net-q4")));
    let p = started.await.expect("no panic").expect("it begins");
    let p = over(&engine, &p.id).await;
    assert_eq!((p.state, p.ready), (PrepareState::Done, false));
    assert_eq!(p.problems, ["The decoder is not here."]);
    assert!(home.installed("net-q4") && !home.installed("net") && !home.installed("decoder"));
    let file = held(&engine, &doc, "n_load", "file").expect("a file");
    assert!(file.ends_with("net-q4.safetensors"), "{file}");
    engine.shutdown().await;
}

/// "Try it" of another size on the library's page, with one size here already: the chosen one comes and goes in.
#[tokio::test(flavor = "multi_thread")]
async fn a_size_is_taken_though_another_one_is_here() {
    let mut home = Home::new("another-size");
    two_files(&mut home);
    home.model("net-q4", "diffusion_model", "net", 90, json!({}));
    let engine = home.engine().await;
    let take = |model: &str| PrepareRequest {
        source: GraphSource::graph(graph(json!({})).with_new_id()),
        origin: Origin::Ui,
        skip: Vec::new(),
        instead: vec![("test.pack".to_owned(), model.to_owned())],
        then_run: false,
        turn: None,
        approvals: Vec::new(),
        asked: true,
        card: Some("test.pack/net".into()),
    };
    let file = |id: &str| {
        let graph = engine.prepared_workflow(id).expect("its workflow");
        let node = graph.nodes.iter().find(|(id, _)| id.as_str() == "n_load");
        let node = node.expect("the loader").1;
        let file = node.inputs.iter().find(|(port, _)| port.as_str() == "file");
        let value = serde_json::to_value(file.expect("its input").1).expect("json");
        let found = value.pointer("/value/name").or(value.pointer("/name"));
        found.and_then(Value::as_str).unwrap_or_default().to_owned()
    };
    for (size, new) in [("net-q4", 2), ("net", 1), ("net-q4", 0)] {
        let p = engine.prepare(take(size)).await.expect("it begins");
        let p = over(&engine, &p.id).await;
        assert_eq!(
            (p.state, p.files.len()),
            (PrepareState::Done, new),
            "{size}"
        );
        assert!(home.installed(size));
        let file = file(&p.id);
        assert!(file.ends_with(&format!("{size}.safetensors")), "{file}");
    }
    engine.shutdown().await;
}

/// A node that is turned off needs its file only once it is turned on.
#[tokio::test(flavor = "multi_thread")]
async fn the_file_of_a_muted_node_is_offered_unticked() {
    let mut home = Home::new("muted");
    two_files(&mut home);
    home.model("style", "lora", "net", 70, json!({}));
    let engine = home.engine().await;
    let style = json!({"type": "test.pack@1.0/Style", "mode": "muted",
        "inputs": {"model": {"from": "n_load:model"}, "lora": open("*", "lora")}});
    let doc = opened(&engine, graph(json!({"n_style": style})));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    let ticks: Vec<(&str, bool, bool)> = (plan.downloads.iter())
        .map(|d| (d.model.as_str(), d.optional, d.chosen))
        .collect();
    assert_eq!(
        ticks,
        [
            ("net", false, true),
            ("decoder", false, true),
            ("style", true, false)
        ]
    );
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    assert!(over(&engine, &p.id).await.ready);
    assert!(!home.installed("style"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn one_file_fails_the_others_arrive_and_retry_gets_it() {
    let mut home = Home::new("fails");
    two_files(&mut home);
    let gone = lock(&home.files.files)
        .remove("net.safetensors")
        .expect("the file");
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let p = over(&engine, &p.id).await;
    assert_eq!((p.state, p.ready), (PrepareState::Failed, false));
    let states: Vec<PrepareFileState> = p.files.iter().map(|f| f.state).collect();
    assert_eq!(states, [PrepareFileState::Failed, PrepareFileState::Done]);
    let problem = p.files[0].problem.as_ref().expect("a reason");
    assert_eq!(problem.help, PrepareHelp::Retry);
    assert_eq!(
        problem.message,
        "huggingface.co/test/files does not have the file any more."
    );
    assert_eq!(held(&engine, &doc, "n_out", "vae").as_deref(), Some(VAE));

    lock(&home.files.files).insert("net.safetensors".into(), gone);
    engine
        .prepare_control(p.id.clone(), PrepareAction::Resume)
        .await
        .expect("retry");
    let p = until("ready", || {
        engine
            .preparations()
            .into_iter()
            .find(|p| p.state == PrepareState::Done)
    })
    .await;
    assert!(
        p.ready && p.files.iter().all(|f| f.problem.is_none()),
        "{p:?}"
    );
    engine.shutdown().await;
}

/// Progress is told from the download's own threads while Pause and Resume are told from the caller's: listeners must
/// hear the changes in the order they were made, or a late "Downloading" follows "Paused".
#[tokio::test(flavor = "multi_thread")]
async fn changes_are_told_in_the_order_they_were_made() {
    let mut home = Home::new("order");
    two_files(&mut home);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    over(&engine, &p.id).await;
    let events = engine.stream();
    std::thread::scope(|s| {
        for _ in 0..8 {
            let (engine, id) = (&engine, &p.id);
            s.spawn(move || {
                for _ in 0..2000 {
                    // The number of the change, as the speed.
                    engine.change(id, false, |k| k.shown.bytes_per_sec += 1);
                }
            });
        }
    });
    let mut last = 0;
    while let Ok(e) = events.try_recv() {
        // Nothing from before: whoever has read a state has already been told it.
        if let EngineEvent::Preparation { preparation } = e {
            assert!(
                preparation.bytes_per_sec > last,
                "{last} then {}",
                preparation.bytes_per_sec
            );
            last = preparation.bytes_per_sec;
        }
    }
    assert!(last > 0);
    engine.shutdown().await;
}

/// The network is gone, and nobody closed the connection: the speed and the time left of before are not true any more.
#[tokio::test(flavor = "multi_thread")]
async fn a_download_nothing_arrives_for_says_that_it_waits() {
    let mut home = Home::new("silent");
    two_files(&mut home);
    home.model("net-big", "diffusion_model", "net", 3 << 20, json!({}));
    home.files.hold("net-big.safetensors", 2 << 20);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let waits = until("the word that it waits", || {
        let mut all = engine.preparations().into_iter();
        all.find(|p| p.files[0].note.as_deref() == Some("Waiting for the connection"))
    })
    .await;
    assert_eq!((waits.bytes_per_sec, waits.seconds_left), (0, None));
    assert!(waits.files[0].done_bytes >= 1 << 20, "{waits:?}");
    home.files.release();
    let p = over(&engine, &p.id).await;
    assert!(p.ready && p.files[0].note.is_none(), "{p:?}");
    engine.shutdown().await;
}

#[test]
fn what_the_setup_does_is_said_without_package_names() {
    use graft_workers::{SetupProgress, StepKey, StepState};
    let at = |step, current: &str| {
        let current = Some(current.to_owned());
        super::job::python_note(&SetupProgress {
            env: None,
            step,
            state: StepState::Running,
            done: 0,
            total: 0,
            exact: true,
            current,
        })
    };
    assert_eq!(at(StepKey::Uv, "Downloading uv 0.13.12"), "Getting Python");
    let packages = "Downloading hf-xet, tokenizers and 18 more";
    assert_eq!(at(StepKey::Packages, packages), "Getting the Python parts");
    let lost = "connection lost, retrying in 32 s (attempt 5 of 6); 1 MB of 20 MB kept";
    assert_eq!(at(StepKey::Uv, lost), "Connection lost, trying again");
}

#[tokio::test(flavor = "multi_thread")]
async fn pause_keeps_what_is_here_and_resume_goes_on_from_there() {
    let mut home = Home::new("pause");
    two_files(&mut home);
    home.model("net-big", "diffusion_model", "net", 3 << 20, json!({}));
    home.files.hold("net-big.safetensors", 2 << 20);
    let engine = home.engine().await;
    let events = engine.stream();
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let (all, id) = (|| engine.preparations(), p.id.clone());
    let half = until("half of it", || {
        all().into_iter().find(|p| p.files[0].done_bytes >= 1 << 20)
    })
    .await;
    assert_eq!(half.files[0].state, PrepareFileState::Downloading);
    // Asked again while it runs, it is the same one.
    assert_eq!(
        engine.prepare(clicked(&doc)).await.expect("the same").id,
        id
    );

    let paused = engine
        .prepare_control(id.clone(), PrepareAction::Pause)
        .await
        .expect("pause");
    assert_eq!(
        (paused.state, paused.bytes_per_sec),
        (PrepareState::Paused, 0)
    );
    assert_eq!(paused.files[0].state, PrepareFileState::Waiting);
    home.files.release();
    let part = home
        .dir
        .join("data/models/diffusion_model/test.pack/.net-big.safetensors.download/file.part");
    assert!(part.is_file());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let still = all().remove(0);
    assert_eq!(still.state, PrepareState::Paused, "{still:?}");

    engine
        .prepare_control(id.clone(), PrepareAction::Resume)
        .await
        .expect("resume");
    assert!(over(&engine, &id).await.ready);
    let asked = lock(&home.files.asked).clone();
    let big: Vec<usize> = asked
        .iter()
        .filter(|a| a.0 == "net-big.safetensors")
        .map(|a| a.1)
        .collect();
    assert!(
        big.len() == 2 && big[0] == 0 && big[1] >= 1 << 20,
        "{asked:?}"
    );
    // Everyone who listens heard of it, with the speed or without. The last state is told just after it can be read.
    use PrepareState::{Done, Downloading, Finishing, Paused};
    let mut seen = Vec::new();
    until("the end to be told", || {
        while let Ok(e) = events.try_recv() {
            if let EngineEvent::Preparation { preparation } = e
                && seen.last() != Some(&preparation.state)
            {
                seen.push(preparation.state);
            }
        }
        (seen.last() == Some(&Done)).then_some(())
    })
    .await;
    assert_eq!(seen, [Downloading, Paused, Downloading, Finishing, Done]);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_throws_the_half_file_away_and_keeps_the_whole_ones() {
    let mut home = Home::new("cancel");
    home.model("net", "diffusion_model", "net", 100, json!({}))
        .model("decoder", "vae", "net", 2 << 20, json!({}));
    home.files.hold("decoder.safetensors", 3 << 19);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let all = || engine.preparations();
    until("half of it", || {
        all().into_iter().find(|p| p.files[1].done_bytes >= 1 << 20)
    })
    .await;
    let gone = engine
        .prepare_control(p.id.clone(), PrepareAction::Cancel)
        .await
        .expect("cancel");
    assert_eq!(gone.state, PrepareState::Cancelled);
    home.files.release();
    let staging = home
        .dir
        .join("data/models/vae/test.pack/.decoder.safetensors.download");
    until("the half file to go", || (!staging.exists()).then_some(())).await;
    assert!(home.installed("net") && !home.installed("decoder"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn it_goes_on_after_a_restart() {
    let mut home = Home::new("restart");
    two_files(&mut home);
    home.model("net-big", "diffusion_model", "net", 3 << 20, json!({}));
    home.files.hold("net-big.safetensors", 2 << 20);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let path = home.dir.join("video.graft");
    engine.save(&doc, Some(path.clone())).expect("saved");
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let all = || engine.preparations();
    until("half of it", || {
        all().into_iter().find(|p| p.files[0].done_bytes >= 1 << 20)
    })
    .await;
    close_halfway(engine, &home.files).await;
    assert!(!home.installed("net-big"));

    home.files.hold("decoder.safetensors", 10);
    let engine = home.engine().await;
    let again = engine.preparations().remove(0);
    assert_eq!(
        (again.id.as_str(), again.title.as_str()),
        (p.id.as_str(), "Test video")
    );
    let doc = engine.open(DocSource::Path { path }).expect("opened");
    home.files.release();
    let p = over(&engine, &p.id).await;
    assert_eq!(
        (p.state, p.ready, p.doc),
        (PrepareState::Done, true, Some(doc.clone())),
        "{:?}",
        p.problems
    );
    let file = held(&engine, &doc, "n_load", "file").expect("a file");
    assert!(file.ends_with("net-big.safetensors"), "{file}");
    let from = |a: &(String, usize)| a.0 == "net-big.safetensors" && a.1 >= 1 << 20;
    assert!(lock(&home.files.asked).iter().any(from));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_disk_is_said_before_anything_is_asked() {
    let mut home = Home::new("disk");
    two_files(&mut home);
    let huge = json!([{"path": "huge.safetensors", "size": 1u64 << 60, "sha256": "a".repeat(64)}]);
    home.models[0]["files"] = huge;
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    let blocked = plan.blocked.expect("no room");
    assert_eq!(blocked.help, PrepareHelp::DownloadFolder);
    let folder = engine.download_folder().display().to_string();
    for said in [
        "Not enough space",
        &folder,
        "are free",
        "Preferences > Models",
    ] {
        assert!(blocked.message.contains(said), "{}", blocked.message);
    }
    let said = engine.prepare(request(&doc)).await.expect_err("no room");
    assert_eq!(said.to_string(), blocked.message);
    assert!(engine.pending_approvals().is_empty() && engine.preparations().is_empty());
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_gated_file_says_what_to_accept_and_where_the_token_goes() {
    let mut home = Home::new("gated");
    two_files(&mut home);
    home.models[0]["gated"] = json!(true);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    assert!(plan.downloads[0].needs_token && plan.blocked.is_none());
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let p = over(&engine, &p.id).await;
    let problem = p.files[0].problem.clone().expect("a reason");
    let page = "https://huggingface.co/test/files".to_owned();
    assert!(
        problem.message.contains(&page) && problem.message.contains("Preferences > Models"),
        "{}",
        problem.message
    );
    assert_eq!(problem.help, PrepareHelp::Token { page });
    assert_eq!(p.files[1].state, PrepareFileState::Done);

    // The token arrives in Preferences, and Retry goes on.
    std::fs::write(home.dir.join("data/test-token"), "t").expect("a token");
    assert!(
        !engine
            .prepare_plan(request(&doc))
            .await
            .expect("a plan")
            .downloads[0]
            .needs_token
    );
    engine
        .prepare_control(p.id.clone(), PrepareAction::Resume)
        .await
        .expect("retry");
    until("ready", || {
        engine.preparations().into_iter().find(|p| p.ready)
    })
    .await;
    let kept = std::fs::read_to_string(home.dir.join("data/prepare.json")).expect("kept");
    assert!(!kept.contains("token"), "{kept}");
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn offline_is_said_at_once_and_in_the_middle() {
    let mut home = Home::new("offline");
    two_files(&mut home);
    home.files.hold("net.safetensors", 10);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let asked = || (!lock(&home.files.asked).is_empty()).then_some(());
    until("the first request", asked).await;
    std::fs::write(home.dir.join("data/network.toml"), "offline = true\n").expect("settings");
    home.files.release();
    let p = over(&engine, &p.id).await;
    assert_eq!(p.state, PrepareState::Failed);
    assert_eq!(
        p.files[1].problem.as_ref().expect("a reason").help,
        PrepareHelp::Network
    );
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    assert_eq!(plan.blocked.expect("offline").help, PrepareHelp::Network);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn what_no_pack_knows_is_named_and_not_searched_for() {
    let mut home = Home::new("unknown");
    two_files(&mut home);
    let engine = home.engine().await;
    let mine = json!({"value": {"name": "mine.safetensors", "kind": "lora", "arch": "net",
        "sources": [{"kind": "url", "url": "https://example.com/mine.safetensors"}]}});
    let style = |lora: Value| json!({"type": "test.pack@1.0/Style", "inputs": {"model": {"from": "n_load:model"}, "lora": lora}});
    let extra = json!({"n_a": style(mine), "n_b": style(open("*", "lora")),
        "n_c": {"type": "other.pack@1.0/Thing", "inputs": {}}});
    let doc = opened(&engine, graph(extra));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    let mut said: Vec<&str> = plan.unknown.iter().map(|u| u.message.as_str()).collect();
    said.sort_unstable();
    assert_eq!(said.len(), 2, "{said:?}");
    assert!(
        said[0].starts_with("Style: choose the net lora yourself:"),
        "{said:?}"
    );
    assert!(
        said[1].starts_with("Style: mine.safetensors is not on this PC, and no pack names a download for it. The workflow says it comes from example.com."),
        "{said:?}"
    );
    let packs: Vec<(&str, &str)> = plan
        .plugins
        .iter()
        .map(|p| (p.name.as_str(), p.message.as_str()))
        .collect();
    assert_eq!(
        packs,
        [(
            "other.pack",
            "The pack other.pack is not installed. Plugins > Install adds it."
        )]
    );
    assert!(!plan.ready && plan.downloads.len() == 2);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn and_then_run_it_runs_it() {
    let mut home = Home::new("run");
    two_files(&mut home);
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let req = PrepareRequest {
        then_run: true,
        ..clicked(&doc)
    };
    let p = engine.prepare(req).await.expect("it begins");
    let p = over(&engine, &p.id).await;
    assert_eq!((p.ready, p.jobs.len()), (true, 1), "{p:?}");
    engine.wait_job(&p.jobs[0]).await.expect("it ran");
    engine.shutdown().await;
}

/// The files a model does not run without come with it; a second download of one file joins the first.
#[tokio::test(flavor = "multi_thread")]
async fn companions_come_along() {
    let mut home = Home::new("needs");
    two_files(&mut home);
    home.models[0]["needs"] = json!(["words"]);
    home.model("words", "lora", "words", 40, json!({}));
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    let words = plan
        .downloads
        .iter()
        .find(|d| d.model == "words")
        .expect("its companion");
    assert_eq!(
        (words.why.as_str(), words.chosen),
        ("The net does not run without it", true)
    );
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    assert!(over(&engine, &p.id).await.ready && home.installed("words"));
    engine.shutdown().await;
}

/// The Python parts are in the same question; when they cannot be set up the files still arrive.
#[tokio::test(flavor = "multi_thread")]
async fn python_parts_are_a_row_of_their_own() {
    let mut home = Home::new("python");
    two_files(&mut home);
    home.pack(|m| {
        m["environment"] = json!({"kind": "python", "python": "3.13", "group": "core"});
        m["nodes"][0]["implementations"] = json!([{"worker": "python", "entry": "t:load"}]);
    });
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
    assert!(
        !plan
            .python
            .as_ref()
            .expect("the Python parts")
            .envs
            .is_empty()
    );
    let p = engine.prepare(clicked(&doc)).await.expect("it begins");
    let p = over(&engine, &p.id).await;
    assert_eq!(p.state, PrepareState::Failed);
    let python = p.python.as_ref().expect("the Python parts");
    assert_eq!(
        python.problem.as_ref().expect("no uv here").help,
        PrepareHelp::Setup
    );
    assert!(p.files.iter().all(|f| f.state == PrepareFileState::Done));
    engine.shutdown().await;
}

/// Dust's programs run in graft.sand3d (its environment and its confinement): a Dust workflow on a fresh data dir lists the build of that
/// environment, with the question that names bpy, beside the Dust file it downloads.
#[tokio::test(flavor = "multi_thread")]
async fn a_dust_workflow_lists_the_sand3d_environment_and_its_bpy_question() {
    let home = Home::new("dust");
    std::fs::write(home.dir.join("data/network.toml"), "offline = true\n").expect("settings");
    let mut config = home.config();
    config.plugin_dirs = crate::builtin_pack_roots();
    let engine = LocalEngine::start(config, true).expect("an engine");
    let envs = engine.environments();
    let sand3d = envs
        .iter()
        .find(|e| e.plugins.iter().any(|p| p.name == "graft.sand3d"))
        .expect("graft.sand3d's environment");
    let torch = envs
        .iter()
        .find(|e| e.plugins.iter().any(|p| p.name == "graft.core"))
        .expect("graft.core's environment");
    let names = ["dust-image-to-3d", "dust-views-to-3d", "dust-text-to-3d"];
    let templates = crate::templates::templates();
    for name in names {
        let t = templates.iter().find(|t| t.name == name).expect(name);
        let doc = opened(&engine, t.new_document());
        let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
        engine.close_document(&doc).expect("closed");
        let python = plan.python.as_ref().expect("the Python parts");
        assert!(
            python.envs.contains(&sand3d.id.0) && python.envs.contains(&torch.id.0),
            "{name}: {:?}",
            python.envs
        );
        assert!(
            python
                .notices
                .iter()
                .any(|n| n.starts_with("graft.sand3d needs bpy 5.2.5 (") && n.contains("GPL-3.0")),
            "{name}: {:?}",
            python.notices
        );
        assert!(
            plan.downloads.iter().any(|d| d.model == "dust-9b-int8"),
            "{name}: {:?}",
            plan.downloads
        );
        assert!(!plan.ready, "{name}");
    }
    engine.shutdown().await;
}

/// Every shipped workflow on a PC without models: each missing file has a row, or a sentence that names it.
#[tokio::test(flavor = "multi_thread")]
async fn every_shipped_workflow_gets_a_whole_list() {
    let home = Home::new("shipped");
    // No question to any server: sizes that the locks do not hold stay estimates.
    std::fs::write(home.dir.join("data/network.toml"), "offline = true\n").expect("settings");
    let mut config = home.config();
    config.plugin_dirs = crate::builtin_pack_roots();
    let engine = LocalEngine::start(config, true).expect("an engine");
    let templates = crate::templates::templates();
    let (mut rows, mut unknown, mut problems) = (0, Vec::new(), Vec::new());
    for t in &templates {
        let doc = opened(&engine, t.new_document());
        let plan = engine.prepare_plan(request(&doc)).await.expect("a plan");
        engine.close_document(&doc).expect("closed");
        rows += plan.downloads.len();
        for d in &plan.downloads {
            let whole =
                d.license.is_some() && d.page.is_some() && d.bytes > 0 && !d.inputs.is_empty();
            assert!(whole, "{}: {d:?}", t.name);
        }
        unknown.extend(
            plan.unknown
                .iter()
                .map(|u| format!("{}: {}", t.name, u.message)),
        );
        problems.extend(plan.problems.iter().map(|p| format!("{}: {p}", t.name)));
        assert!(plan.plugins.is_empty(), "{}: {:?}", t.name, plan.plugins);
    }
    assert!(rows > 250, "{rows} rows in {} workflows", templates.len());
    assert_eq!(unknown.len(), 3, "{unknown:#?}");
    // Pictures, clips and sounds are the user's own.
    let own = |p: &String| p.ends_with(": nothing is chosen for file yet.");
    let other: Vec<&String> = problems.iter().filter(|p| !own(p)).collect();
    assert!(other.is_empty() && !problems.is_empty(), "{other:#?}");
    engine.shutdown().await;
}

/// The fault of two cards: the choice between sizes of a model was made for the largest card, the worker computes
/// on its first device. A model sized for a 24 GB card does not fit the 12 GB card the worker has.
#[test]
fn the_room_is_the_card_the_worker_runs_on_not_the_largest() {
    use graft_workers::host::{Card, parse_cards};
    let card = |name: &str, gb: u64| Card {
        name: name.into(),
        total: gb << 30,
    };
    let small_first = vec![card("small", 12), card("large", 24)];
    let large_first = vec![card("large", 24), card("small", 12)];
    let named = |cards| room_of(cards, Some(64 << 30)).card.map(|(name, _)| name);
    assert_eq!(named(small_first).as_deref(), Some("small"));
    assert_eq!(named(large_first).as_deref(), Some("large"));
    assert_eq!(named(Vec::new()), None);
    // And the order the driver and `CUDA_VISIBLE_DEVICES` give is the worker's own.
    let smi = "0, Small, 12288\n1, Large, 24576\n";
    assert_eq!(named(parse_cards(smi, None)).as_deref(), Some("Small"));
    assert_eq!(
        named(parse_cards(smi, Some("1,0"))).as_deref(),
        Some("Large")
    );
}

/// The sizes a lock does not list are asked for with one request each: not while Graft works offline.
#[tokio::test]
async fn offline_the_setup_plan_asks_no_server() {
    let home = Home::new("offline-plan");
    let pack = home.dir.join("packs/graft.core");
    std::fs::create_dir_all(&pack).expect("a folder");
    let manifest = json!({
        "manifest_version": 1, "name": "graft.core", "version": "0.1.0", "title": "Core", "license": "",
        "sdk": ">=0.1, <0.2", "nodes": [], "models": [], "manifest_hash": "",
        "environment": {"kind": "python", "python": "3.13", "group": "torch"}
    });
    std::fs::write(pack.join("graft-plugin.json"), manifest.to_string()).expect("a manifest");
    std::fs::write(
        pack.join("pyproject.toml"),
        "[project]\nname = \"x\"\ndependencies = [\"unsized\"]\n",
    )
    .expect("a project");
    let url = std::fs::read_to_string(home.dir.join("data/network.toml")).expect("settings");
    let url = url.split('"').nth(1).expect("the server");
    let locked = format!(
        "version = 1\n[[package]]\nname = \"x\"\nversion = \"0.1.0\"\nsource = {{ editable = \".\" }}\ndependencies = [{{ name = \"unsized\" }}]\n\
         [[package]]\nname = \"unsized\"\nversion = \"1.0\"\nsource = {{ registry = \"{url}/simple\" }}\nwheels = [{{ url = \"{url}/unsized-1.0-py3-none-any.whl\" }}]\n"
    );
    std::fs::write(pack.join("uv.lock"), locked).expect("a lock");
    let engine = home.engine().await;
    let asked = || {
        lock(&home.files.asked)
            .iter()
            .any(|(f, _)| f.starts_with("unsized"))
    };

    std::fs::write(home.dir.join("data/network.toml"), "offline = true\n").expect("settings");
    assert!(!engine.env_setup_plan().await.envs.is_empty());
    engine.core_setup_plan().await;
    assert!(!asked(), "offline, nothing is asked");

    std::fs::write(home.dir.join("data/network.toml"), "offline = false\n").expect("settings");
    engine.core_setup_plan().await;
    assert!(asked(), "online, the size is asked for");
}

/// The driver answers after the first workflow is on screen: what was offered without knowing the card is told to look again.
#[tokio::test]
async fn whoever_shows_an_offer_hears_when_the_card_is_known() {
    let home = Home::new("room-known");
    let engine = home.engine().await;
    let events = engine.subscribe();
    let changed = || {
        let all = std::iter::from_fn(|| events.try_recv().ok());
        all.filter(|e| matches!(e, crate::EngineEvent::ModelsChanged))
            .count()
    };
    changed();
    let room = Room {
        card: Some(("NVIDIA GeForce RTX 5070".into(), 12 * GIB)),
        ..engine.models().room()
    };
    engine.set_room(room.clone());
    assert_eq!(engine.models().room(), room);
    assert_eq!(changed(), 1);
    engine.set_room(room);
    assert_eq!(changed(), 0, "the same again is no news");
}
