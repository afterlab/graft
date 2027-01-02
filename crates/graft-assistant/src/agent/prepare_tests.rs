//! "Install what this workflow needs", from the message to "ready": a pack with two small models, and a file server on
//! this PC that holds one of them back.

use super::{
    tests::{App, ask, ended, last, text, tools, until, with_packs},
    *,
};
use crate::{
    chats::{End, ToolState},
    fake::Step,
};
use graft_core::{
    EngineEvent, Preparation, PrepareAction, PreparePlan, PrepareState, graph::TurnEdits,
};
use serde_json::{Value, json};
use std::{io::Read, path::Path, sync::Condvar};

type Gate = Arc<(Mutex<bool>, Condvar)>;

/// Serves the files of a folder; `vae` only after the gate has opened.
fn serve(dir: &Path) -> (String, Gate) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let gate: Gate = Arc::default();
    let (dir, wait) = (dir.to_owned(), gate.clone());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let (dir, wait) = (dir.clone(), wait.clone());
            std::thread::spawn(move || {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    let mut one = [0];
                    stream.read_exact(&mut one)?;
                    head.push(one[0]);
                }
                let head = String::from_utf8_lossy(&head).into_owned();
                let name = head.split(' ').nth(1).unwrap_or_default();
                let name = name.rsplit('/').next().unwrap_or_default().to_owned();
                let body = std::fs::read(dir.join(&name))?;
                let mut open = lock(&wait.0);
                while name.starts_with("vae") && !*open {
                    open = wait.1.wait(open).unwrap();
                }
                drop(open);
                let len = body.len();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
                );
                std::io::Write::write_all(&mut stream, &[head.as_bytes(), &body].concat())
            });
        }
    });
    (url, gate)
}

/// A pack whose `Decode` takes a net and a VAE, both declared, and the server that has them.
fn pack(dir: &Path) -> Gate {
    let files = dir.join("files");
    std::fs::create_dir_all(&files).unwrap();
    let (url, gate) = serve(&files);
    std::fs::write(
        dir.join("network.toml"),
        format!("hf_endpoint = \"{url}\"\n"),
    )
    .unwrap();
    let model = |id: &str, kind: &str| {
        let head = format!(r#"{{"{id}":{{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}}}"#);
        let mut body = (head.len() as u64).to_le_bytes().to_vec();
        body.extend_from_slice(head.as_bytes());
        body.extend([7; 64]);
        let file = format!("{id}.safetensors");
        std::fs::write(files.join(&file), &body).unwrap();
        let sha = graft_core::types::fs_util::sha256_file(&files.join(&file), None).unwrap();
        json!({"id": id, "title": format!("The {id}"), "kind": kind, "arch": "net", "source": {"type": "hugging_face", "repo": "test/files", "revision": "c0"},
            "license": {"name": "apache-2.0"},
            "files": [{"path": file, "size": body.len(), "sha256": sha}]})
    };
    let input = |name: &str, kind: &str| json!({"name": name, "ty": format!("ModelFile<{kind}>"), "widget": {"model": {"kind": kind, "arch": "net"}}});
    let manifest = json!({
        "manifest_version": 1, "name": "test.pack", "version": "0.1.0", "title": "Test", "license": "", "sdk": ">=0.1, <0.2",
        "nodes": [{"id": "NetDecode", "version": "1.0", "title": "Decode", "category": "t", "output_node": true,
            "inputs": [input("net", "diffusion_model"), input("vae", "vae")], "outputs": [],
            "implementations": [{"worker": "rust", "entry": "none"}]}],
        "models": [model("net", "diffusion_model"), model("vae", "vae")], "manifest_hash": ""
    });
    let at = dir.join("packs/test.pack");
    std::fs::create_dir_all(&at).unwrap();
    std::fs::write(at.join("graft-plugin.json"), manifest.to_string()).unwrap();
    gate
}

async fn app(name: &str, mut steps: Vec<Step>) -> (App, Talk, Gate) {
    let node = json!([{"op": "add_node", "id": "decode", "type": "NetDecode"}]);
    steps.insert(0, Step::call("edit_graph", json!({"ops": node})));
    steps.insert(1, Step::say("There it is."));
    let mut gate = None;
    let app = with_packs(name, steps, |dir| gate = Some(pack(dir))).await;
    let talk = app.talk();
    ask(&talk, "Add a decoder").await;
    (app, talk, gate.unwrap())
}

fn install() -> Step {
    Step::call("prepare_workflow", json!({}))
}

/// Waits for the question and gives its id and its list.
async fn question(talk: &Talk) -> (String, PreparePlan) {
    let s = until(talk, "the question", |s| {
        matches!(s.state, State::Question(_))
    })
    .await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    let plan = PreparePlan::asked(&q).expect("the question has the list");
    (q.id.clone(), plan)
}

async fn over(app: &App, id: &str) -> Preparation {
    let events = app.engine.subscribe();
    loop {
        let all = app.engine.preparations();
        let p = all.into_iter().find(|p| p.id == id).unwrap();
        if p.state.is_over() {
            return p;
        }
        let more =
            async { while !matches!(events.recv().await, Ok(EngineEvent::Preparation { .. })) {} };
        let _ = tokio::time::timeout(Duration::from_millis(500), more).await;
    }
}

async fn inputs(app: &App) -> Value {
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    serde_json::to_value(&graph).unwrap()["nodes"]["decode"]["inputs"].clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn one_question_then_it_goes_on_after_the_answer_and_the_turn_can_be_undone() {
    let steps = vec![
        install(),
        Step::say("It is being installed."),
        Step::say("Half of it is here."),
    ];
    let (app, talk, gate) = app("install", steps).await;
    let empty = inputs(&app).await;
    talk.send("Install what this workflow needs".into());
    let (id, plan) = question(&talk).await;
    let files: Vec<&str> = plan.downloads.iter().map(|d| d.model.as_str()).collect();
    assert_eq!(files, ["net", "vae"]);
    talk.answer_list(&id, Vec::new(), Vec::new());

    // The turn is over while the second file is still on its way.
    let s = ended(&talk).await;
    let (turn, used) = (last(&s).id.clone(), tools(&s)[0].clone());
    assert_eq!(
        (&last(&s).end, used.state),
        (&Some(End::Answered), ToolState::Done)
    );
    assert!(
        used.result.contains("background")
            && used.result.contains("do not wait")
            && used.result.contains("\n- The net, "),
        "{}",
        used.result
    );
    let work = used.preparation.expect("the card's data");
    let now = app.engine.preparations().pop().unwrap();
    assert_eq!(
        (&now.id, now.turn.as_deref(), now.state),
        (&work, Some(turn.as_str()), PrepareState::Downloading)
    );

    // Asked meanwhile, the model knows how far it is.
    let s = ask(&talk, "How far is it?").await;
    assert_eq!(text(&s), "Half of it is here.");
    let asked = app.fake.asked().pop().unwrap();
    let said = asked.params["messages"].as_array().unwrap().last().unwrap();
    let said = said["text"].as_str().unwrap();
    assert!(
        said.contains("its models are being installed: ") && said.contains("of 2 files are here"),
        "{said}"
    );

    *lock(&gate.0) = true;
    gate.1.notify_all();
    let done = over(&app, &work).await;
    assert_eq!(
        (done.state, done.ready),
        (PrepareState::Done, true),
        "{done:?}"
    );
    let filled = inputs(&app).await;
    for port in ["net", "vae"] {
        let name = filled[port]["value"]["name"].as_str().unwrap_or_default();
        assert!(name.ends_with(&format!("{port}.safetensors")), "{filled}");
    }
    assert_eq!(talk.edits(&turn), TurnEdits::Newest);
    talk.undo(&turn);
    assert_eq!(inputs(&app).await, empty);
}

#[tokio::test(flavor = "multi_thread")]
async fn not_now_and_stop_download_nothing() {
    let steps = vec![install(), Step::say("All right."), install()];
    let (app, talk, _gate) = app("not-now", steps).await;
    talk.send("Install what this workflow needs".into());
    let (id, _) = question(&talk).await;
    talk.answer(&id, false, false);
    let s = ended(&talk).await;
    let used = tools(&s)[0];
    assert!(
        used.state == ToolState::Failed && used.result.contains("not now"),
        "{used:?}"
    );
    assert_eq!(used.preparation, None);

    talk.send("Install it after all".into());
    question(&talk).await;
    talk.stop();
    let s = ended(&talk).await;
    assert_eq!(last(&s).end, Some(End::Stopped));
    assert!(app.engine.pending_approvals().is_empty());
    assert_eq!(app.engine.preparations(), []);
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_after_the_answer_leaves_the_download_alone_and_cancel_ends_it() {
    let long = Step {
        word_ms: 30,
        ..Step::say(&"word ".repeat(400))
    };
    let (app, talk, _gate) = app("go-on", vec![install(), long]).await;
    talk.send("Install what this workflow needs".into());
    let (id, _) = question(&talk).await;
    let vae = ("test.pack".to_owned(), "vae".to_owned());
    talk.answer_list(&id, Vec::new(), vec![vae]);
    until(&talk, "writing", |s| s.state == State::Writing).await;
    talk.stop();
    ended(&talk).await;
    let work = app.engine.preparations().pop().unwrap();
    assert_eq!(work.state, PrepareState::Downloading);
    let cancelled = app
        .engine
        .prepare_control(work.id.clone(), PrepareAction::Cancel)
        .await;
    assert_eq!(cancelled.unwrap().state, PrepareState::Cancelled);
}

/// A message while a model downloads is read at once, and the download goes on to its end.
#[tokio::test(flavor = "multi_thread")]
async fn a_download_goes_on_while_a_message_is_read() {
    let get = Step::call(
        "download_models",
        json!({"plugin": "test.pack", "model": "vae"}),
    );
    let (app, talk, gate) = app("steer-get", vec![get, Step::say("It is on its way.")]).await;
    talk.send("Get the VAE".into());
    let s = until(&talk, "the question", |s| {
        matches!(s.state, State::Question(_))
    })
    .await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    // While it asks, the message waits for the answer.
    talk.steer("how large is it?".into());
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(matches!(talk.snapshot().state, State::Question(_)));
    talk.answer(&q.id, true, false);
    let s = ended(&talk).await;
    assert_eq!(text(&s), "It is on its way.");
    let used = tools(&s)[0];
    assert!(
        used.state == ToolState::Done && used.result.starts_with("The download of vae goes on"),
        "{used:?}"
    );
    assert!(last(&s).said().all(|s| s.is_read()));
    *lock(&gate.0) = true;
    gate.1.notify_all();
    let began = std::time::Instant::now();
    let here = || {
        let all = app.engine.models().declared();
        let vae = all.into_iter().find(|d| d.model.id == "vae").unwrap();
        app.engine.models().installed(&vae).is_some()
    };
    while !here() {
        assert!(began.elapsed().as_secs() < 20, "it never came");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
