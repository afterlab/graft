//! What the tools say that read a part, take an edit back, run a part or bring a file in.

use super::{
    size_tests::with_large,
    tests::{App, app, ask, text, tools, until},
};
use crate::{
    Assistant, State,
    chats::ToolState,
    fake::{Fake, Step},
};
use graft_core::{DocSource, EngineApi as _};
use serde_json::{Value, json};

/// What each call of one turn answered, and whether it was done.
async fn answers(app: &App, calls: &[(&str, Value)]) -> Vec<(bool, String)> {
    let steps = calls.iter().map(|(n, a)| Step::call(n, a.clone()));
    let steps = steps.chain([Step::say("Done.")]).collect();
    let assistant = Assistant::scripted(app.engine.clone(), Fake::steps(steps));
    let s = ask(&assistant.talk(&app.doc).unwrap(), "Go on").await;
    assert_eq!(text(&s), "Done.");
    let all = tools(&s);
    all.iter()
        .map(|t| (t.state == ToolState::Done, t.result.clone()))
        .collect()
}

async fn answer(app: &App, name: &str, args: Value) -> String {
    let (done, text) = answers(app, &[(name, args)]).await.remove(0);
    assert!(done, "{name}: {text}");
    text
}

fn string(id: &str, value: &str) -> Value {
    json!({"op": "add_node", "id": id, "type": "String", "inputs": {"value": {"value": value}}})
}

#[tokio::test(flavor = "multi_thread")]
async fn a_part_of_a_large_workflow_is_read_whole() {
    let app = with_large("parts", Vec::new()).await;
    let asked = [
        ("get_graph", json!({"scope": "sg_3", "types": ["Switch"]})),
        ("get_graph", json!({"nodes": ["n_vae4"]})),
        ("get_graph", json!({"upstream": "n_show2"})),
        ("get_graph", json!({"nodes": ["nobody"]})),
        ("describe_node", json!({"type": "@sub/sg_2"})),
        ("validate_graph", json!({"group": "model.missing"})),
        ("validate_graph", json!({"node": "n_pick"})),
        (
            "validate_graph",
            json!({"group": "file.missing", "offset": 300}),
        ),
        ("validate_graph", json!({"group": "file.missing"})),
        ("validate_graph", json!({"path": true})),
        ("get_graph", json!({"layout": true})),
    ];
    let all = answers(&app, &asked).await;
    for ((name, args), (_, said)) in asked.iter().zip(&all) {
        assert!(said.len() <= 6_000, "{name} {args}: {} bytes", said.len());
        println!("== {name} {args}\n{said}");
    }
    let said = |i: usize| all[i].1.as_str();
    assert!(said(0).contains("n_pick: Switch") && !said(0).contains("n_pic0"));
    assert!(said(1).contains("n_vae4: LoadVAE") && said(1).contains("n_see4: PreviewAny"));
    assert!(!said(1).contains("n_vae5"));
    assert!(said(2).contains("n_call2") && !said(2).contains("n_call3"));
    assert!(!all[3].0, "{}", said(3));
    assert!(
        said(4).contains("outputs:\n- out: List<Image>"),
        "{}",
        said(4)
    );
    assert!(said(4).contains("1 call:\n- n_call2"), "{}", said(4));
    assert!(said(5).starts_with("10 problems:\n"), "{}", said(5));
    assert_eq!(said(5).matches("is not installed").count(), 10);
    assert!(said(6).contains("Index 1 is empty"), "{}", said(6));
    assert_eq!(said(7).lines().count(), 11, "{}", said(7));
    assert!(said(8).contains("more: offset "), "{}", said(8));
    assert!(said(9).contains("A run would not start"), "{}", said(9));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_edit_is_looked_at_first_and_taken_back_by_its_id() {
    let app = app("undo-id", Vec::new()).await;
    let add = json!({"ops": [string("one", "a fox"), string("two", "a hen")], "preview": true});
    let said = answer(&app, "edit_graph", add.clone()).await;
    assert!(
        said.starts_with("Nothing is changed yet. It would change 2 nodes"),
        "{said}"
    );
    let (revision, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    assert!(graph.nodes.is_empty());

    let add = json!({"ops": add["ops"]});
    let said = answer(&app, "edit_graph", add).await;
    let id = said.split("This edit: ").nth(1).expect(&said);
    let id = id.split(',').next().unwrap().to_owned();
    // The user's own change of a node of it stays, with the reason.
    let theirs =
        json!({"ops": [{"op": "set_input", "scope": "root", "to": "one:value", "value": "mine"}]});
    let theirs = serde_json::from_value(theirs).unwrap();
    let by = graft_core::graph::Origin::Ui;
    app.engine
        .edit_graph(app.doc.clone(), theirs, None, by)
        .await
        .unwrap();
    let said = answer(&app, "get_graph", json!({"since": revision})).await;
    assert!(
        said.contains("added:\none: String value=\"mine\""),
        "{said}"
    );
    let said = answer(&app, "edit_graph", json!({"undo": id})).await;
    assert!(said.starts_with(&format!("Took {id} back.")), "{said}");
    assert!(said.contains("\nLeft as it is: "), "{said}");
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    let left: Vec<String> = graph.nodes.keys().map(ToString::to_string).collect();
    assert_eq!(left, ["one"]);

    let both = json!({"undo": id, "ops": [string("three", "x")]});
    let refused = answers(&app, &[("edit_graph", both), ("edit_graph", json!({}))]).await;
    assert!(refused.iter().all(|(done, _)| !done), "{refused:?}");
}

/// A part that is run to see whether it works sends nothing and saves nothing; a plain run does what it always did.
#[tokio::test(flavor = "multi_thread")]
async fn a_test_run_holds_what_leaves_the_workflow() {
    let app = app("test-run", Vec::new()).await;
    let http = json!({"url": {"value": "http://127.0.0.1:9"}, "body": {"value": "none"}, "method": {"value": "GET"}});
    let ops = json!({"ops": [
        {"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": http},
        {"op": "add_node", "id": "got", "type": "PreviewAny", "inputs": {"value": {"from": "send:text"}}},
        string("words", "a fox"),
        {"op": "add_node", "id": "see", "type": "PreviewAny", "inputs": {"value": {"from": "words:value"}}},
    ]});
    let all = answers(
        &app,
        &[
            ("edit_graph", ops),
            ("validate_graph", json!({"targets": ["got"]})),
            ("run", json!({"test": true})),
            ("run", json!({"targets": ["send", "see"]})),
        ],
    )
    .await;
    println!("{all:#?}");
    let said = |i: usize| all[i].1.as_str();
    assert!(all.iter().all(|(done, _)| *done), "{all:?}");
    assert!(
        said(1).contains("It would hold back: send ("),
        "{}",
        said(1)
    );
    assert!(
        said(1).contains("It would leave out: got (needs send)"),
        "{}",
        said(1)
    );
    assert!(said(2).contains("Held back: send ("), "{}", said(2));
    assert!(
        said(2).contains("Did not run: got (needs send)"),
        "{}",
        said(2)
    );
    // What was asked for and did not run is said before anything else.
    assert!(said(3).starts_with("send: "), "{}", said(3));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_file_is_looked_at_and_brought_in_with_a_yes() {
    let app = app("import", Vec::new()).await;
    let file = app.folder().join("downloads/soft.safetensors");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let name = "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight";
    let head =
        format!(r#"{{"{name}":{{"dtype":"F16","shape":[4,1280],"data_offsets":[0,10240]}}}}"#);
    let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(head.as_bytes());
    bytes.resize(bytes.len() + 10240, 1);
    std::fs::write(&file, bytes).unwrap();
    let said = answer(&app, "import_model", json!({"path": file})).await;
    assert!(
        said.starts_with("lora, sdxl, ") && said.contains("Nothing was done yet"),
        "{said}"
    );

    let steps = vec![
        Step::call("import_model", json!({"path": file, "start": true})),
        Step::say("Done."),
    ];
    let assistant = Assistant::scripted(app.engine.clone(), Fake::steps(steps));
    let talk = assistant.talk(&app.doc).unwrap();
    talk.send("Bring it in".into());
    let s = until(&talk, "a question", |s| {
        matches!(s.state, State::Question(_))
    })
    .await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    talk.answer(&q.id, true, false);
    let s = until(&talk, "the end", |s| s.state == State::Idle).await;
    let used = tools(&s);
    assert_eq!(used[0].state, ToolState::Done, "{}", used[0].result);
    assert!(
        used[0].result.contains("The user agreed.")
            || used[0].result.contains("It is in Graft now"),
        "{}",
        used[0].result
    );
}

/// A revision the workflow never had, or had before it was opened again.
#[tokio::test(flavor = "multi_thread")]
async fn a_revision_that_is_gone_is_said() {
    let mut app = app("too-old", Vec::new()).await;
    answer(&app, "edit_graph", json!({"ops": [string("one", "x")]})).await;
    let file = app.folder().join("one.graft.json");
    let file = app
        .engine
        .save_document(app.doc.clone(), Some(file))
        .await
        .unwrap();
    app.engine.close_document(&app.doc).unwrap();
    app.doc = app
        .engine
        .open_document(DocSource::Path { path: file })
        .await
        .unwrap();
    let said = answer(&app, "get_graph", json!({"since": 0})).await;
    assert!(said.contains("too long ago"), "{said}");
}
