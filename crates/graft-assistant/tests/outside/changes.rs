//! What a program is told of the workflow with each message: the whole block once, then only what changed.

use super::*;
use graft_core::graph::{Item, Scope, SelectOp, Transaction};

#[path = "../../src/agent/large.rs"]
mod large;

/// The part between the marks of each message it was sent, and of what was said into a turn, in order.
fn blocks(app: &App) -> Vec<String> {
    fn texts(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) => {
                // The newest stands at the end: what was said before may quote one.
                if let Some(at) = s.rfind("<workflow>\n") {
                    let end = s.rfind("</workflow>").expect("its end");
                    out.push(s[at..end].to_owned());
                }
            }
            Value::Array(all) => all.iter().for_each(|v| texts(v, out)),
            Value::Object(all) => all.values().for_each(|v| texts(v, out)),
            _ => {}
        }
    }
    let ways = [
        "turn/start",
        "turn/steer",
        "session/prompt",
        "_session/steering",
    ];
    let mut out = Vec::new();
    for m in app.log() {
        if ways.iter().any(|w| m["method"] == *w) {
            texts(&m["params"], &mut out);
        }
    }
    out
}

fn newest(app: &App) -> String {
    blocks(app).pop().expect("a message")
}

fn is_whole(block: &str) -> bool {
    block.starts_with("<workflow>\ntitle: ")
}

/// The user changes something in the window.
async fn change(app: &App, doc: &DocId, mut ops: Value) {
    for op in ops.as_array_mut().unwrap() {
        op["scope"] = json!("root");
    }
    let tx = json!({"label": "Edit", "ops": ops});
    let tx: Transaction = serde_json::from_value(tx).unwrap();
    let done = app.engine.edit_graph(doc.clone(), tx, None, Origin::Ui);
    done.await.unwrap();
}

fn string(id: &str, value: &str) -> Value {
    json!({"op": "add_node", "id": id, "type": "graft.std@1.0/String", "inputs": {"value": {"value": value}}})
}

fn title(id: &str, title: &str) -> Value {
    json!({"op": "set_node_title", "id": id, "title": title})
}

#[tokio::test(flavor = "multi_thread")]
async fn ten_messages_about_a_large_workflow_say_it_once() {
    for agent in Agent::ALL {
        let mut app = app("ten", agent).await;
        let large = DocSource::Json {
            graph: large::large(),
        };
        app.doc = app.engine.open_document(large).await.unwrap();
        let doc = app.doc.clone();
        let talk = app.talk();
        ask(&talk, "say 0").await;
        let first = newest(&app);
        assert!(
            is_whole(&first) && first.len() <= 3_000,
            "{} {first}",
            first.len()
        );
        assert!(first.contains("310 problems file.missing"), "{first}");
        for i in 1..10 {
            let change_of = match i {
                // Nothing in between.
                4 => None,
                // A problem goes, and one comes.
                5 => Some(json!([{"op": "remove_nodes", "ids": ["n_see3", "n_vae3"]}])),
                6 => Some(
                    json!([{"op": "add_node", "id": "n_new", "type": "graft.std@1.0/PreviewAny"}]),
                ),
                7 => Some(json!([string("n_words", "a fox")])),
                _ => Some(json!([title("n_call1", &format!("Title {i}"))])),
            };
            if let Some(ops) = change_of {
                change(&app, &doc, ops).await;
            }
            ask(&talk, &format!("say {i}")).await;
            let now = newest(&app);
            println!("{i}: {} {now}", now.len());
            assert!(now.starts_with("<workflow>\nsince revision "), "{i}: {now}");
            assert!(now.len() <= 500, "{i}: {} bytes: {now}", now.len());
            let (says, others) = match i {
                4 => ("what is not said here is as it was\n", "changed:"),
                5 => (
                    "problems that are gone: model.missing n_vae3:vae",
                    "new problems",
                ),
                6 => ("new problems:\nproblem: n_new", "gone"),
                7 => ("added:\nn_words: String value=\"a fox\"", "problem"),
                _ => ("changed: n_call1 title: \"Title ", "problem"),
            };
            assert!(now.contains(says) && !now.contains(others), "{i}: {now}");
        }
        assert_eq!(
            blocks(&app).iter().filter(|b| is_whole(b)).count(),
            2,
            "one for each workflow"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn its_own_edit_is_no_news_and_the_users_is() {
    for agent in Agent::ALL {
        let app = app("news", agent).await;
        let doc = app.doc.clone();
        let talk = app.talk();
        ask(&talk, &format!("{}\n{}", add("one"), add("two"))).await;
        ask(&talk, "say a").await;
        let now = newest(&app);
        assert!(!is_whole(&now) && !now.contains("added"), "{now}");
        // Between two of its calls the user changes something: that it has not heard of.
        talk.send(format!("slow 40\n{}", add("three")).as_str().into());
        until(&talk, "some words", |s| text(s).contains("w3 ")).await;
        change(&app, &doc, json!([string("mine", "x")])).await;
        ended(&talk).await;
        ask(&talk, "say b").await;
        let now = newest(&app);
        assert!(now.contains("\nmine: String"), "{now}");
        // The choice of nodes is no edit, and is told.
        let mine = Item::Node(Scope::Root, "mine".into());
        let pick = SelectOp::Set(vec![mine]);
        let picked = app.engine.set_selection(doc.clone(), pick, Origin::Ui);
        picked.await.unwrap();
        ask(&talk, "say c").await;
        assert!(
            newest(&app).contains("\nselected: mine"),
            "{}",
            newest(&app)
        );
        ask(&talk, "say d").await;
        assert!(!newest(&app).contains("selected"), "{}", newest(&app));
    }
}

/// What is said into a turn counts as a message, once the program has read it.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_into_the_turn_brings_the_changes_once() {
    for agent in Agent::ALL {
        let app = app("steer-news", agent).await;
        let doc = app.doc.clone();
        change(&app, &doc, json!([string("one", "x")])).await;
        let talk = app.talk();
        talk.send("slow 40\nsay The end".into());
        until(&talk, "some words", |s| text(s).contains("w3 ")).await;
        change(&app, &doc, json!([string("between", "x")])).await;
        talk.steer("say also".into());
        ended(&talk).await;
        let now = newest(&app);
        assert!(
            !is_whole(&now) && now.contains("\nbetween: String"),
            "{now}"
        );
        ask(&talk, "say next").await;
        let now = newest(&app);
        assert!(!is_whole(&now) && !now.contains("between"), "{now}");
    }
}

/// One it did not take was not read: the next message brings the same changes again.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_it_did_not_read_is_not_counted() {
    for agent in Agent::ALL {
        let app = app_with("unread", agent, &["--late-steering"], Vec::new(), true).await;
        let doc = app.doc.clone();
        change(&app, &doc, json!([string("one", "x")])).await;
        let talk = app.talk();
        talk.send("slow 20\nsay The end".into());
        until(&talk, "some words", |s| text(s).contains("w3 ")).await;
        change(&app, &doc, json!([string("between", "x")])).await;
        talk.steer("say also".into());
        ended(&talk).await;
        until(&talk, "all is read", |s| {
            s.state == State::Idle && s.chat.waiting.is_empty()
        })
        .await;
        ended(&talk).await;
        assert!(
            newest(&app).contains("\nbetween: String"),
            "{}",
            newest(&app)
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_start_another_workflow_and_a_lost_revision_bring_the_whole_block() {
    for agent in Agent::ALL {
        let app = app("anew", agent).await;
        let doc = app.doc.clone();
        change(&app, &doc, json!([string("one", "x")])).await;
        let talk = app.talk();
        ask(&talk, "say a").await;
        ask(&talk, "say b").await;
        assert!(!is_whole(&newest(&app)));
        // The program is gone.
        ask(&talk, "crash").await;
        ask(&talk, "say c").await;
        assert!(is_whole(&newest(&app)), "{}", newest(&app));
        ask(&talk, "say d").await;
        assert!(!is_whole(&newest(&app)));
        // More edits than are kept.
        for i in 0..520 {
            change(&app, &doc, json!([title("one", &i.to_string())])).await;
        }
        ask(&talk, "say e").await;
        assert!(is_whole(&newest(&app)), "{}", newest(&app));
        // More is different than the workflow is long.
        let ops: Vec<Value> = (0..30).map(|i| string(&format!("n{i}"), "x")).collect();
        change(&app, &doc, ops.into()).await;
        ask(&talk, "say f").await;
        let ids: Vec<String> = (0..30).map(|i| format!("n{i}")).collect();
        change(&app, &doc, json!([{"op": "remove_nodes", "ids": ids}])).await;
        ask(&talk, "say g").await;
        assert!(is_whole(&newest(&app)), "{}", newest(&app));
        // Another workflow, in the same chat.
        let s = ask(
            &talk,
            &step("open_template", json!({"name": "qwen-image-21-edit"})),
        )
        .await;
        assert_eq!(
            tools(&s)[0].state,
            ToolState::Done,
            "{}",
            tools(&s)[0].result
        );
        assert_ne!(s.doc, doc);
        ask(&talk, "say h").await;
        assert!(is_whole(&newest(&app)), "{}", newest(&app));
        ask(&talk, "say i").await;
        assert!(!is_whole(&newest(&app)), "{}", newest(&app));
    }
}

/// The path of a file of an asset is known as one only while it is whole: it is taken out before anything is cut.
#[tokio::test(flavor = "multi_thread")]
async fn half_a_path_of_an_assets_file_does_not_go_out() {
    for agent in Agent::ALL {
        let app = app("half", agent).await;
        let doc = app.doc.clone();
        let assets = shelf(&app).await;
        let far = app
            .dir
            .join("PRIVATE")
            .join("so far ".repeat(8).trim())
            .join("deep ".repeat(12).trim());
        std::fs::create_dir_all(&far).unwrap();
        let file = far.join("her.txt");
        std::fs::write(&file, "STORY").unwrap();
        let edit = AssetEdit {
            files: Some(vec![FileInput::of(graft_core::types::FileSource::Path {
                path: file.clone(),
                link: true,
            })]),
            ..AssetEdit::default()
        };
        let all = app.engine.assets();
        all.edit(assets[0].id.clone(), assets[0].rev, edit)
            .await
            .unwrap();
        let talk = app.talk();
        let value = file.display().to_string();
        change(&app, &doc, json!([string("one", &value)])).await;
        ask(&talk, "say a").await;
        change(
            &app,
            &doc,
            json!([{"op": "set_input", "to": "one:value", "value": "other"}]),
        )
        .await;
        ask(&talk, "say b\ntool get_graph {\"since\": 1}").await;
        assert!(
            newest(&app).contains("changed: one:value=\"other\" (was \"(a file of an asset)\")"),
            "{}",
            newest(&app)
        );
        app.never(&["PRIVATE", "so far"], "it is where a file of an asset is");
    }
}
