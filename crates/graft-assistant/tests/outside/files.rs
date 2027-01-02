//! A file or folder that is new to the workflow is asked about before an edit or a run of a program lets it in.

use super::*;

/// The files the user was asked about since the last call.
fn asked(events: &graft_core::EventStream) -> Vec<String> {
    let mut out = Vec::new();
    while let Ok(e) = events.try_recv() {
        if let graft_core::EngineEvent::ApprovalRequested { req } = e {
            let kind = json!(req.kind);
            if kind["kind"] == "file_use" {
                out.push(kind["file"].as_str().unwrap().to_owned());
            }
        }
    }
    out
}

fn drawing(id: &str, file: &Path) -> Value {
    json!({"op": "add_node", "id": id, "type": "SvgToPng", "inputs": {"file": {"value": {"path": file}}}})
}

fn edit(ops: Value) -> String {
    step("edit_graph", json!({"ops": ops}))
}

const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="30"><text>HER WORDS</text></svg>"##;

#[tokio::test(flavor = "multi_thread")]
async fn a_program_asks_before_it_brings_a_file_into_the_workflow() {
    for agent in Agent::ALL {
        let app = app("files", agent).await;
        let talk = app.talk();
        let events = app.engine.clone().subscribe();
        let private = app.dir.join("private");
        std::fs::create_dir_all(&private).unwrap();
        let [first, second, sketch] = ["first.svg", "second.svg", "sketch.svg"].map(|name| {
            let path = private.join(name);
            std::fs::write(&path, SVG).unwrap();
            path
        });
        let names = |all: &[&Path]| -> Vec<String> {
            all.iter().map(|p| p.display().to_string()).collect()
        };
        let see = json!({"op": "add_node", "id": "see", "type": "PreviewAny", "inputs": {"value": {"from": "pic:image"}}});

        // No: no edit, not even to look at what it would do, and one question for both. A file that is not there asks the
        // same: the answer does not tell.
        let preview = json!({"preview": true, "ops": [drawing("pic", &first)]});
        let gone = private.join("gone.svg");
        let message = [
            step("edit_graph", preview),
            edit(json!([drawing("pic", &first)])),
            edit(json!([drawing("pic", &gone)])),
        ];
        let s = through(&talk, &message.join("\n"), false).await;
        assert_eq!(asked(&events), names(&[&first, &gone]));
        let used = tools(&s);
        assert!(used.iter().all(|t| t.state != ToolState::Done), "{used:#?}");
        assert!(app.nodes().await.is_empty());
        let log = std::fs::read_to_string(app.dir.join("log")).unwrap();
        assert!(!log.contains("HER WORDS"));

        // Yes: it is in, and is not asked about again in this chat.
        let message = [
            edit(json!([drawing("pic", &first), see])),
            "tool run {}".into(),
        ];
        through(&talk, &message.join("\n"), true).await;
        assert_eq!(asked(&events), names(&[&first]));
        let again = json!([drawing("again", &first), {"op": "remove_nodes", "ids": ["again"]}]);
        let s = through(&talk, &edit(again), false).await;
        assert!(asked(&events).is_empty());
        assert_eq!(
            tools(&s)[0].state,
            ToolState::Done,
            "{}",
            tools(&s)[0].result
        );

        // A run with other values brings files in too.
        let runs = app.engine.runtime().jobs().len();
        let set = json!({"sets": [{"pic:file": {"path": second}}]});
        let s = through(&talk, &step("run", set.clone()), false).await;
        assert_eq!(asked(&events), names(&[&second]));
        assert_ne!(tools(&s)[0].state, ToolState::Done);
        assert_eq!(app.engine.runtime().jobs().len(), runs, "nothing ran");
        let s = through(&talk, &step("run", set), true).await;
        assert_eq!(asked(&events), names(&[&second]));
        assert_eq!(
            tools(&s)[0].state,
            ToolState::Done,
            "{}",
            tools(&s)[0].result
        );

        // A folder by its text, and one that the run puts together.
        let folder = |input: Value| json!({"op": "add_node", "id": "all", "type": "LoadImagesFromFolder", "inputs": {"folder": input}});
        let s = through(
            &talk,
            &edit(json!([folder(json!({"value": private}))])),
            false,
        )
        .await;
        assert_eq!(asked(&events), names(&[&private]));
        assert_ne!(tools(&s)[0].state, ToolState::Done);
        let parts = json!({"parts.0": {"value": app.dir}, "parts.1": {"value": "/private"}});
        let join = json!({"op": "add_node", "id": "path", "type": "StringConcat", "inputs": parts});
        let ops = json!([join, folder(json!({"from": "path:text"}))]);
        let s = through(&talk, &edit(ops), false).await;
        let said = asked(&events);
        assert!(
            said.len() == 1 && said[0].contains("“/private”"),
            "{said:?}"
        );
        assert_ne!(tools(&s)[0].state, ToolState::Done);

        // What it was given: an attachment, and what its own run made.
        let draft = Draft {
            text: edit(json!([drawing("given", &sketch)])),
            pictures: vec![sketch.clone()],
            ..Draft::default()
        };
        talk.send(draft);
        let s = ended(&talk).await;
        assert_eq!(
            tools(&s)[0].state,
            ToolState::Done,
            "{}",
            tools(&s)[0].result
        );
        let jobs = app.engine.runtime().jobs();
        let made = jobs.iter().flat_map(|j| &j.outputs).next().unwrap();
        let load = json!({"op": "add_node", "id": "made", "type": "LoadImage", "inputs": {"file": {"value": {"path": made.path}}}});
        let s = through(&talk, &edit(json!([load])), false).await;
        assert_eq!(
            tools(&s)[0].state,
            ToolState::Done,
            "{}",
            tools(&s)[0].result
        );
        assert!(asked(&events).is_empty());

        // A new chat asks anew, also for what is beside the workflow's folder; what is in it needs no question.
        let flows = app.dir.join("workflows");
        std::fs::create_dir_all(&flows).unwrap();
        std::fs::write(flows.join("own.svg"), SVG).unwrap();
        let (file, doc) = (flows.join("film.graft"), app.doc.clone());
        app.engine.save_document(doc, Some(file)).await.unwrap();
        assert!(app.assistant.new_chat(&app.doc).is_some());
        let talk = app.talk();
        let own = edit(json!([drawing("own", &flows.join("own.svg"))]));
        let out = edit(json!([drawing("out", &flows.join("../private/gone.svg"))]));
        let s = through(&talk, &format!("{own}\n{out}"), false).await;
        assert_eq!(asked(&events).len(), 1);
        let states: Vec<bool> = tools(&s)
            .iter()
            .map(|t| t.state == ToolState::Done)
            .collect();
        assert_eq!(states, [true, false], "{:#?}", tools(&s));

        // An MCP client says itself what it may read.
        let client = graft_mcp::assets::Access::new(graft_mcp::assets::Reader::Client);
        let mut op = drawing("theirs", &gone);
        op["type"] = json!("graft.std@1.0/SvgToPng");
        let ops = json!({"ops": [op]});
        let reply = mcp(&app, &client, &app.doc, "edit_graph", ops).await;
        assert!(!reply.is_error, "{}", words_of(&reply));
        assert!(asked(&events).is_empty());
    }
}
