//! The tools as the assistant in the app calls them: in the process, on one workflow, one undo step per turn.

use graft_core::{
    ASSISTANT, Config, DocId, DocSource, EngineApi, JobStatus, LocalEngine,
    graph::{CoalesceKey, EditOp, Origin, Transaction, TurnEdits},
};
use graft_mcp::{
    assets::{Access, Reader},
    call::{Call, Caller},
    call_tool,
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::sync::Notify;

/// A caller in the process; `stop` gives the call up.
#[derive(Default)]
struct Turn {
    said: Mutex<Vec<String>>,
    stop: Notify,
}

#[async_trait::async_trait]
impl Caller for Turn {
    fn name(&self) -> String {
        ASSISTANT.into()
    }
    fn wants_progress(&self) -> bool {
        true
    }
    async fn progress(&self, _: f64, _: Option<f64>, message: String) {
        self.said.lock().unwrap().push(message);
    }
    async fn cancelled(&self) {
        self.stop.notified().await;
    }
}

struct App {
    local: Arc<LocalEngine>,
    engine: Arc<dyn EngineApi>,
    caller: Turn,
    dir: PathBuf,
}

impl Drop for App {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl App {
    fn start(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-caller-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        // Many runs with one call are a question; "Agent actions: allow" is the answer here.
        let config = Config {
            approvals: graft_core::ApprovalsSection {
                agent_actions: graft_core::ApprovalMode::Allow,
                ..config.approvals
            },
            ..config
        };
        let local = LocalEngine::start(config, true).unwrap();
        Self {
            engine: local.clone(),
            local,
            caller: Turn::default(),
            dir,
        }
    }

    async fn open(&self, title: &str) -> DocId {
        let title = title.to_owned();
        let src = DocSource::New { title };
        self.engine.open_document(src).await.unwrap()
    }

    /// Whether the tool refused, and its first answer.
    async fn call(
        &self,
        doc: &DocId,
        turn: &CoalesceKey,
        tool: &str,
        args: Value,
    ) -> (bool, Value) {
        let call = Call {
            engine: &self.engine,
            caller: &self.caller,
            attached: true,
            doc: Some(doc.clone()),
            turn: Some(turn.clone()),
            assets: &Access::new(Reader::Here),
        };
        let args = args.as_object().cloned();
        let reply = match call_tool(&call, tool, args).await.expect("a tool") {
            Ok(reply) | Err(reply) => reply,
        };
        let block = serde_json::to_value(&reply.content[0]).unwrap();
        let text = block["text"].as_str().unwrap();
        let answer = serde_json::from_str(text).unwrap_or_else(|_| json!(text));
        (reply.is_error, answer)
    }

    async fn ok(&self, doc: &DocId, turn: &CoalesceKey, tool: &str, args: Value) -> Value {
        let (error, answer) = self.call(doc, turn, tool, args).await;
        assert!(!error, "{tool}: {answer}");
        answer
    }

    async fn nodes(&self, doc: &DocId) -> usize {
        self.engine
            .get_graph(doc.clone())
            .await
            .unwrap()
            .1
            .nodes
            .len()
    }
}

fn text_node(id: &str) -> Value {
    json!({"ops": [{"op": "add_node", "id": id, "type": "graft.std@1.0/String", "inputs": {"value": {"value": id}}}]})
}

#[tokio::test(flavor = "multi_thread")]
async fn a_caller_with_its_own_document_works_on_that_one_only() {
    let app = App::start("doc");
    let (mine, other) = (app.open("mine").await, app.open("other").await);
    assert_eq!(app.local.active_document(), Some(other.clone()));
    let turn = CoalesceKey::turn("1");
    app.ok(&mine, &turn, "edit_graph", text_node("aa")).await;
    let mut named = text_node("bb");
    named["doc"] = json!(other.0);
    app.ok(&mine, &turn, "edit_graph", named).await;
    assert_eq!((app.nodes(&mine).await, app.nodes(&other).await), (2, 0));
    let path = json!({"path": app.dir.join("any.graft")});
    let (refused, why) = app.call(&mine, &turn, "validate_graph", path).await;
    assert!(
        refused && why.as_str().unwrap().contains("open workflow"),
        "{why}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_edits_of_a_turn_are_one_undo_step_with_the_callers_name() {
    let app = App::start("turn");
    let doc = app.open("turn").await;
    let turn = CoalesceKey::turn("1");
    let steps = || {
        let origins = |s: &mut graft_core::graph::Session| {
            let undo = s.history().undo.iter();
            undo.map(|e| e.origin.clone()).collect::<Vec<_>>()
        };
        app.local.with_session(&doc, origins).unwrap()
    };
    app.ok(&doc, &turn, "edit_graph", text_node("aa")).await;
    // A click on the canvas.
    app.local.with_session(&doc, |s| s.end_coalescing());
    app.ok(&doc, &turn, "edit_graph", text_node("bb")).await;
    let client = ASSISTANT.to_owned();
    assert_eq!(steps(), [Origin::Mcp { client }]);

    // Undo and Redo from the chat.
    assert_eq!(app.local.turn_edits(&doc, &turn), TurnEdits::Newest);
    assert!(app.local.redo_turn(&doc, &turn).unwrap().is_none());
    assert!(app.local.undo_turn(&doc, &turn).unwrap().is_some());
    assert_eq!(app.nodes(&doc).await, 0);
    assert_eq!(app.local.turn_edits(&doc, &turn), TurnEdits::Undone);
    assert!(app.local.redo_turn(&doc, &turn).unwrap().is_some());
    assert_eq!(app.nodes(&doc).await, 2);

    // An edit of the user's own: the chat leaves it alone, and what the turn does next is a second step.
    let mut op = text_node("mine")["ops"][0].take();
    op["scope"] = json!("root");
    let op: EditOp = serde_json::from_value(op).unwrap();
    let tx = Transaction {
        ops: vec![op],
        label: None,
        coalesce: None,
    };
    let edited = app.engine.edit_graph(doc.clone(), tx, None, Origin::Ui);
    edited.await.unwrap();
    assert_eq!(app.local.turn_edits(&doc, &turn), TurnEdits::Older);
    assert!(app.local.undo_turn(&doc, &turn).unwrap().is_none());
    app.ok(&doc, &turn, "edit_graph", text_node("cc")).await;
    assert_eq!(steps().len(), 3);
    assert!(app.local.undo_turn(&doc, &turn).unwrap().is_some());
    assert_eq!(app.nodes(&doc).await, 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_reports_to_the_caller_and_ends_with_it() {
    let app = App::start("run");
    let doc = app.open("run").await;
    let turn = CoalesceKey::turn("1");
    app.ok(&doc, &turn, "edit_graph", text_node("aa")).await;
    let show = json!({"ops": [{"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "aa:value"}}}]});
    app.ok(&doc, &turn, "edit_graph", show).await;
    let done = app.ok(&doc, &turn, "run", json!({"wait": true})).await;
    assert_eq!(done["status"], "succeeded");
    let said = app.caller.said.lock().unwrap().clone();
    assert!(said.iter().any(|m| m.ends_with("succeeded")), "{said:?}");

    // Given up before it began to wait: the queued runs are cancelled, not left behind.
    app.caller.stop.notify_one();
    let many = json!({"wait": true, "count": 500});
    let (error, why) = app.call(&doc, &turn, "run", many).await;
    assert!(
        error && why.as_str().unwrap().contains("cancelled"),
        "{why}"
    );
    let open = |s: JobStatus| !graft_mcp::wait::is_terminal(s);
    let left = async {
        while app.local.runtime().jobs().iter().any(|j| open(j.status)) {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    };
    let soon = std::time::Duration::from_secs(20);
    tokio::time::timeout(soon, left)
        .await
        .expect("every run ends");
    let jobs = app.local.runtime().jobs();
    assert!(jobs.iter().any(|j| j.status == JobStatus::Cancelled));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_template_opens_by_name_and_wrong_names_lead_to_one() {
    let app = App::start("template");
    let doc = app.open("empty").await;
    let turn = CoalesceKey::turn("1");
    let (error, why) = app
        .call(&doc, &turn, "open_template", json!({"name": "upscale"}))
        .await;
    assert!(error, "{why}");
    let why = why.as_str().unwrap();
    assert!(
        why.contains("the closest: ") && why.contains("upscale"),
        "{why}"
    );

    let found = app
        .ok(
            &doc,
            &turn,
            "list_templates",
            json!({"query": "sdxl", "limit": 2}),
        )
        .await;
    let rows = found.as_array().unwrap();
    assert_eq!(rows.len(), 2);
    let opened = app
        .ok(
            &doc,
            &turn,
            "open_template",
            json!({"name": rows[0]["name"]}),
        )
        .await;
    let new = DocId(opened["doc"].as_str().unwrap().to_owned());
    assert_ne!(new, doc);
    assert!(app.nodes(&new).await > 0);
    assert_eq!(
        app.nodes(&doc).await,
        0,
        "the caller's own document is not touched"
    );
    let infos = app.engine.list_documents().await.unwrap();
    let info = infos.iter().find(|d| d.doc == new).unwrap();
    assert_eq!(json!(info.title), rows[0]["title"]);
}

/// Every shipped template opens; what is missing then is a model or a file of the user's own.
#[tokio::test(flavor = "multi_thread")]
async fn every_template_opens_without_a_broken_link() {
    let app = App::start("templates");
    let doc = app.open("empty").await;
    let turn = CoalesceKey::turn("1");
    let all = app.ok(&doc, &turn, "list_templates", json!({})).await;
    let all = all.as_array().unwrap();
    assert!(all.len() > 100);
    for t in all {
        let name = &t["name"];
        let opened = app
            .ok(&doc, &turn, "open_template", json!({"name": name}))
            .await;
        let new = DocId(opened["doc"].as_str().unwrap().to_owned());
        let (_, found) = app.call(&new, &turn, "validate_graph", json!({})).await;
        for d in found["diagnostics"].as_array().unwrap() {
            let code = d["code"].as_str().unwrap();
            let fine = code.starts_with("model.") || code == "input.required";
            let fine = fine || d["severity"] != "error";
            assert!(fine, "{name}: {d}");
        }
        app.engine.close_document(new).await.unwrap();
    }
}

/// The user's own templates stand beside Graft's: they say so, and nothing tells where their files are.
#[tokio::test(flavor = "multi_thread")]
async fn the_users_own_templates_are_found_and_opened() {
    use graft_core::{templates::own, trash_bin::Bin};
    let app = App::start("own-templates");
    let doc = app.open("empty").await;
    let turn = CoalesceKey::turn("1");
    let folder = app.engine.templates_folder().unwrap();
    let mut graph = graft_core::graph::GraphDoc::new("x");
    graph.meta.description = "kiosk signs for the winter fair".into();
    let bin = Bin::Folder(app.dir.join("trash"));
    for name in ["Fair signs", "SDXL text to image"] {
        own::save(&folder, name, &graph, Some(b"png"), false, &bin).unwrap();
    }
    std::fs::write(folder.join("Broken.graft"), "{").unwrap();
    let rows = app
        .ok(
            &doc,
            &turn,
            "list_templates",
            json!({"query": "winter fair", "limit": 2}),
        )
        .await;
    let first = &rows[0];
    assert_eq!(
        (&first["yours"], &first["title"]),
        (&json!(true), &json!("Fair signs"))
    );
    let all = app.ok(&doc, &turn, "list_templates", json!({})).await;
    let text = all.to_string();
    let place = app.dir.file_name().unwrap().to_string_lossy();
    assert!(!text.contains(&*place) && !text.contains(".graft") && !text.contains("Broken"));
    let shipped = all
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "sdxl-text-to-image");
    assert!(shipped.unwrap().get("yours").is_none());
    let opened = |name: &str| {
        let args = json!({"name": name});
        let (app, doc, turn) = (&app, &doc, &turn);
        async move {
            let answer = app.ok(doc, turn, "open_template", args).await;
            let new = DocId(answer["doc"].as_str().unwrap().to_owned());
            let infos = app.engine.list_documents().await.unwrap();
            let info = infos.into_iter().find(|d| d.doc == new).unwrap();
            assert!(info.path.is_none(), "a new workflow, in no file");
            (info.title, app.nodes(&new).await)
        }
    };
    assert_eq!(opened("yours/Fair signs").await, ("Fair signs".into(), 0));
    assert_eq!(opened("fair signs").await.1, 0);
    // The title of one of Graft's opens Graft's, as before; the user's has a name of its own.
    assert!(opened("SDXL text to image").await.1 > 0);
    assert_eq!(opened("yours/SDXL text to image").await.1, 0);
    let (refused, why) = app
        .call(
            &doc,
            &turn,
            "open_template",
            json!({"name": "signs winter"}),
        )
        .await;
    assert!(
        refused
            && why
                .as_str()
                .unwrap()
                .contains("yours/Fair signs (the user's own)"),
        "{why}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preview_stays_while_it_is_shown_or_asked_for_and_is_named_when_it_went() {
    let app = App::start("previews");
    let turn = CoalesceKey::turn("1");
    let doc = app.open("shown").await;
    let node = json!({"ops": [{"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText",
                               "inputs": {"text": {"value": "a"}}}]});
    app.ok(&doc, &turn, "edit_graph", node).await;
    let run = |text: &str| {
        let req = graft_core::RunRequest {
            source: graft_core::GraphSource::Doc { doc: doc.clone() },
            inputs: Default::default(),
            set: vec![("show:text".into(), json!(text))],
            targets: Default::default(),
            count: 1,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            hold: Default::default(),
            values: Default::default(),
            origin: Origin::Cli,
        };
        async {
            let job = app.engine.run(req).await.unwrap().remove(0);
            while app.local.job_snapshot(&job).unwrap().status != JobStatus::Succeeded {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            job
        }
    };
    let file = |job: &graft_core::JobId| {
        let record = app.local.job_snapshot(job).unwrap().outputs.remove(0);
        (record.path.exists(), record.removed)
    };
    let clear = || app.engine.clear_storage(graft_core::StoragePart::Temp);
    let (first, second) = (run("one").await, run("two").await);
    let args = |job: &graft_core::JobId| json!({"job_id": job.0});

    // The node shows the second one; nobody needs the first.
    assert!(clear().await.unwrap().bytes > 0);
    assert_eq!(
        (file(&first), file(&second)),
        ((false, true), (true, false))
    );
    let gone = app.ok(&doc, &turn, "get_outputs", args(&first)).await;
    let gone = &gone["outputs"][0];
    assert_eq!(gone["removed"], json!(true), "{gone}");
    assert!(
        gone["thumbnail"]
            .as_str()
            .unwrap()
            .contains("preview no longer kept"),
        "{gone}"
    );

    // A client that was just told the path can still read it after the workflow is closed.
    let there = app.ok(&doc, &turn, "get_outputs", args(&second)).await;
    assert!(there["outputs"][0].get("removed").is_none(), "{there}");
    let third = run("three").await;
    app.engine.close_document(doc.clone()).await.unwrap();
    clear().await.unwrap();
    assert_eq!(
        (file(&second), file(&third)),
        ((true, false), (false, true))
    );
}
