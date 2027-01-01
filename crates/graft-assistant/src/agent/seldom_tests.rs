//! The tools behind `more_tools`.

use crate::agent::{
    DOOR, MORE,
    tests::{App, app, ask, text, tools},
};
use crate::{
    Assistant,
    chats::ToolState,
    fake::{Fake, Step},
};
use graft_core::EngineApi as _;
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

/// A tool that moved behind the door is still called by its name, and both ways say the same.
#[tokio::test(flavor = "multi_thread")]
async fn each_works_by_its_name_and_through_the_door() {
    let app = app("door", Vec::new()).await;
    let string = json!({"op": "add_node", "id": "one", "type": "String", "inputs": {"value": {"value": "a fox"}}});
    let all = answers(&app, &[("edit_graph", json!({"ops": [string]}))]).await;
    assert!(all[0].0, "{all:?}");
    let note = json!({"rect": [0, 0, 200, 100], "text": "mind the fox", "color": "label3"});
    let args = |name: &str| match name {
        "workflows" => json!({"action": "tabs"}),
        "edit_more" => json!({"ops": [{"op": "add_note", "note": note}]}),
        "edit_frames" => json!({"frames": [{"do": "add", "title": "Words", "nodes": ["one"]}]}),
        "set_selection" => json!({"nodes": ["one"]}),
        "import_model" => json!({"path": "nothing/there.safetensors"}),
        "download_models" => json!({"plugin": "graft.core", "model": "none"}),
        "mark_outputs" => json!({"paths": ["/nowhere/fox.png"], "mark": "keep"}),
        _ => json!({}),
    };
    for name in MORE {
        let through = json!({"tool": name, "arguments": args(name)});
        let both = answers(&app, &[(name, args(name)), (DOOR, through)]).await;
        let refused = ["import_model", "download_models", "mark_outputs"].contains(&name);
        println!("== {name}\n{}", both[0].1);
        for (done, said) in &both {
            assert_eq!(*done, !refused, "{name}: {said}");
            assert!(!said.contains("there is no tool"), "{name}: {said}");
            assert!(said.len() < 6_000, "{name}: {} bytes", said.len());
        }
    }
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    let notes = json!(graph).to_string().matches("mind the fox").count();
    assert_eq!(notes, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_workflow_is_saved_under_a_name_and_never_over_another() {
    let app = app("saving", Vec::new()).await;
    let save = |name: &str| ("workflows", json!({"action": "save", "name": name}));
    let all = answers(
        &app,
        &[
            ("workflows", json!({"action": "save"})),
            save("../outside"),
            save("Winter fox"),
            ("workflows", json!({"action": "save"})),
            ("workflows", json!({"action": "saved", "name": "winter"})),
            ("workflows", json!({"action": "compare", "with": "saved"})),
            ("workflows", json!({"action": "new", "name": "Another"})),
            save("Winter fox"),
            ("workflows", json!({"action": "tabs"})),
        ],
    )
    .await;
    let kept = app.folder().join("workflows/Winter fox.graft");
    assert!(kept.is_file(), "{all:#?}");
    let said = |i: usize| all[i].1.as_str();
    assert!(!all[0].0 && said(0).contains("give it a name"));
    assert!(!all[1].0, "{}", said(1));
    assert!(
        all[2].0 && said(2).contains("Winter fox.graft"),
        "{}",
        said(2)
    );
    assert!(all[3].0, "its own file: {}", said(3));
    assert!(said(4).starts_with("\"Winter fox\", "), "{}", said(4));
    assert!(said(5).contains("say the same"), "{}", said(5));
    assert!(all[6].0 && said(6).contains("It is empty."), "{}", said(6));
    assert!(
        !all[7].0 && said(7).contains("another workflow is saved as"),
        "{}",
        said(7)
    );
    let here: Vec<&str> = said(8)
        .lines()
        .filter(|l| l.contains("this chat's"))
        .collect();
    assert!(
        here.len() == 1 && here[0].contains("\"Another\""),
        "{}",
        said(8)
    );
}
