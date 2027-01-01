//! Runs that hold something, through the core: with Graft's real sending nodes and a server on this computer that writes
//! down what it is asked, and an outputs folder that stays empty.

use super::*;
use crate::{Config, EngineApi as _, GraphSource, RunRequest};
use graft_engine::{JobSnapshot, JobStatus};
use graft_graph::{Hold, Origin};
use serde_json::{Value, json};
use std::{
    io::{Read as _, Write as _},
    net::TcpListener,
    path::PathBuf,
    sync::Mutex,
};

const BOTH: Hold = Hold {
    requests: true,
    files: true,
};

struct Home {
    dir: PathBuf,
    url: String,
    asked: Arc<Mutex<Vec<String>>>,
}

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-held-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let asked: Arc<Mutex<Vec<String>>> = Arc::default();
        let paths = asked.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut head = [0; 4096];
                let n = stream.read(&mut head).unwrap_or(0);
                let head = String::from_utf8_lossy(&head[..n]).into_owned();
                let path = head.split(' ').nth(1).unwrap_or_default().to_owned();
                crate::util::lock(&paths).push(path);
                let answer = "HTTP/1.1 200 X\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                let _ = stream.write_all(answer.as_bytes());
            }
        });
        Home { dir, url, asked }
    }

    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.dir.join("data"),
            outputs_dir: self.dir.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }

    fn asked(&self) -> usize {
        std::mem::take(&mut *crate::util::lock(&self.asked)).len()
    }

    fn saved(&self) -> usize {
        std::fs::read_dir(self.dir.join("outputs")).unwrap().count()
    }

    /// A request to the server.
    fn send(&self, path: &str) -> Value {
        json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": self.url}, "path": {"value": path},
            "method": {"value": "GET"}, "body": {"value": "none"}}})
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(nodes: Value, subgraphs: Value, hold: Hold) -> RunRequest {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ab",
        "meta": {"title": "Held"}, "nodes": nodes, "subgraphs": subgraphs});
    RunRequest {
        source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
        inputs: Default::default(),
        set: Vec::new(),
        targets: Default::default(),
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold,
        values: Default::default(),
        origin: Origin::Mcp {
            client: "test".into(),
        },
    }
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": from}}})
}

fn text(text: &str) -> Value {
    json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": text}}})
}

fn end(engine: &Arc<LocalEngine>, request: RunRequest) -> Vec<JobSnapshot> {
    engine.handle().block_on(async {
        let mut all = Vec::new();
        for job in engine.run(request).await.unwrap() {
            all.push(engine.wait_job(&job).await.unwrap());
        }
        all
    })
}

fn held(snap: &JobSnapshot) -> Vec<&str> {
    let mut held: Vec<&str> = snap.held.iter().map(|h| h.node.as_str()).collect();
    held.sort();
    held
}

/// Graft's own sending nodes and one that saves, at the top and in every kind of body. An agent's run is asked nothing:
/// it does nothing outside Graft.
#[test]
fn nothing_is_sent_saved_or_asked() {
    let home = Home::new("sends");
    let engine = home.engine();
    std::fs::write(
        home.dir.join("tri.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .unwrap();
    let value = |v: Value| json!({"value": v});
    let body = |gives: &str, inputs: Value, accept: bool| {
        let out = |name: &str, from: &str| json!({"name": format!("{gives}{name}"), "type": "String", "from": from});
        let mut outputs = vec![out("said", "send:text")];
        if accept {
            outputs.push(json!({"name": "accept", "type": "Bool", "from": "yes:result"}));
        }
        let one = if accept {
            json!({"from": "$in:attempt"})
        } else {
            json!({"value": 1})
        };
        json!({"title": "b", "inputs": inputs, "outputs": outputs, "nodes": {"send": home.send("/body"), "beside": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "beside"}}},
            "yes": {"type": "graft.std@1.0/Compare", "inputs": {"op": {"value": "ge"}, "a": one, "b": {"value": 0}}}}})
    };
    let mesh = json!({"type": "graft.std@1.0/Remesh", "inputs": {"file": {"value": {"path": home.dir.join("tri.obj")}}}});
    let request = run(
        json!({
            "send": home.send("/top"), "mesh": mesh, "after": show("send:text"), "beside": show("text:text"), "text": text("beside"),
            "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": value(json!("a")), "items.1": value(json!("b"))}},
            "map": {"type": "graft.flow@1.0/Map", "props": {"body": "map", "over": ["x"]}, "inputs": {"x": {"from": "list:list"}}},
            "loop": {"type": "graft.flow@1.0/Loop", "props": {"body": "loop"}, "inputs": {"count": value(json!(2))}},
            "if": {"type": "graft.flow@1.0/If", "props": {"then": "if", "else": "if"}, "inputs": {"cond": value(json!(true))}},
            "retry": {"type": "graft.flow@1.0/Retry", "props": {"body": "retry", "on_exhausted": "fail"}, "inputs": {"max_attempts": value(json!(2)), "seed": value(json!({"mode": "fixed", "value": 1}))}},
            "retry_said": show("retry:said"), "if_said": show("if:said"), "map_said": show("map:said"), "loop_said": show("loop:collect_said"),
        }),
        json!({"map": body("", json!([{"name": "x", "type": "String"}]), false), "loop": body("collect_", json!([]), false), "if": body("", json!([]), false),
            "retry": body("", json!([{"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}]), true)}),
        BOTH,
    );
    let snap = end(&engine, request.clone()).remove(0);
    assert_eq!(snap.status, JobStatus::Succeeded, "{:?}", snap.error);
    assert_eq!(
        held(&snap),
        [
            "if/then/send",
            "loop[0]/send",
            "loop[1]/send",
            "map[0]/send",
            "map[1]/send",
            "mesh",
            "retry[0]/send",
            "send"
        ]
    );
    let skipped: Vec<&str> = snap.not_run.iter().map(|n| n.why.as_str()).collect();
    assert!(
        skipped.contains(&"needs send") && skipped.contains(&"needs if/then/send"),
        "{skipped:?}"
    );
    let shown: Vec<&str> = snap.outputs.iter().map(|o| o.node.as_str()).collect();
    for node in [
        "beside",
        "if/then/beside",
        "retry[0]/beside",
        "map[1]/beside",
        "loop[1]/beside",
    ] {
        assert!(
            shown.contains(&node),
            "{node} ran: {shown:?} {:?} {:?}",
            snap.nodes,
            snap.not_run
        );
    }
    assert!(
        snap.outputs
            .iter()
            .all(|o| !o.path.starts_with(home.dir.join("outputs")))
    );
    assert_eq!((home.asked(), home.saved()), (0, 0));

    // A check says the same before it runs.
    let told = engine.handle().block_on(async {
        let source = engine.source_graph(&request.source).unwrap();
        let input = engine
            .compile_input(source, &RunRequestParts::of(&request))
            .unwrap();
        let plan = engine
            .compile_blocking(Arc::new(input), None)
            .await
            .unwrap();
        engine.run_path(&request, &plan).await.unwrap()
    });
    let mut told: Vec<&str> = told.held.iter().map(|h| h.node.as_str()).collect();
    told.sort();
    assert_eq!(
        told,
        [
            "if/then/send",
            "loop/send",
            "map/send",
            "mesh",
            "retry/send",
            "send"
        ]
    );
    assert_eq!(home.asked(), 0);
}

/// What a held node would read is made or named when it is missing, as in every run.
#[test]
fn a_missing_variable_is_named() {
    let home = Home::new("missing");
    let engine = home.engine();
    let mut send = home.send("/x");
    send["inputs"]["key"] = json!({"from": "key:secret"});
    let key = json!({"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "NOT_SET_ANYWHERE"}}});
    let snap = end(
        &engine,
        run(json!({"key": key, "send": send}), json!({}), BOTH),
    )
    .remove(0);
    let said = snap.error.expect("the run fails").message;
    assert!(said.contains("NOT_SET_ANYWHERE"), "{said}");
    assert_eq!(home.asked(), 0);
}

/// Without hold the same node does send, also when its answer is known from before; with it nothing of that is used.
#[test]
fn a_known_answer_is_no_way_around_and_running_again_keeps_the_hold() {
    let home = Home::new("known");
    let engine = home.engine();
    let nodes = json!({"send": home.send("/known"), "show": show("send:text")});
    let mine = |hold| RunRequest {
        origin: Origin::Ui,
        ..run(nodes.clone(), json!({}), hold)
    };
    assert!(end(&engine, mine(Hold::default()))[0].held.is_empty());
    assert_eq!(home.asked(), 1);
    let snap = end(&engine, mine(BOTH)).remove(0);
    assert_eq!(
        (held(&snap), snap.outputs.len(), home.asked()),
        (vec!["send"], 0, 0)
    );
    assert_eq!(snap.not_run[0].why, "needs send");

    // Running again reads what was kept on disk. Only a run that has not succeeded is kept.
    engine.pause_queue(false);
    let (kept, job) = engine.handle().block_on(async {
        let job = engine.run(mine(BOTH)).await.unwrap().remove(0);
        let kept = engine.keep_run(&job).unwrap();
        assert!(engine.resume_queue().await.is_none());
        (kept.expect("this engine queued it"), job)
    });
    let again = engine.handle().block_on(async {
        engine.wait_job(&job).await.unwrap();
        let again = engine.run_again(vec![kept]).await.unwrap();
        engine.wait_job(&again[0]).await.unwrap()
    });
    assert_eq!((held(&again), home.asked()), (vec!["send"], 0));
}

/// The runs of a held batch differ as they always do, and leave the seeds where they were.
#[test]
fn a_held_batch_uses_up_no_seed() {
    let home = Home::new("seeds");
    let engine = home.engine();
    let nodes = json!({
        "pick": {"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "{0|1|2|3|4|5|6|7|8|9}".repeat(8)}, "seed": {"value": {"mode": "increment", "value": 7}}}},
        "show": show("pick:text"),
    });
    let texts = |hold| {
        let request = RunRequest {
            count: 3,
            ..run(nodes.clone(), json!({}), hold)
        };
        let ends = end(&engine, request);
        ends.iter()
            .map(|s| s.outputs[0].text.clone().unwrap())
            .collect::<Vec<_>>()
    };
    let first = texts(BOTH);
    assert!(first[0] != first[1] && first[1] != first[2], "{first:?}");
    assert_eq!(texts(BOTH), first);
    assert_eq!(texts(Hold::default()), first, "no held run took a seed");
    assert_ne!(texts(Hold::default()), first);
}

/// The target is told first, with that it did not run.
#[test]
fn a_held_target_is_told_first() {
    let home = Home::new("target");
    let engine = home.engine();
    let nodes = json!({"a": home.send("/a"), "z": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"from": "a:text"}}}});
    let request = RunRequest {
        targets: serde_json::from_value(json!({"kind": "nodes", "nodes": ["z"]})).unwrap(),
        ..run(nodes, json!({}), BOTH)
    };
    let snap = end(&engine, request).remove(0);
    assert_eq!(snap.held[0].node, "z");
    assert!(
        snap.held[0].why.starts_with("This target did not run. "),
        "{:?}",
        snap.held
    );
}

/// A plugin that declares nothing and imports requests is held with the line that shows it, and one whose code shows
/// nothing is not. Neither has an environment here: what a run that holds something would need is named, not built.
#[test]
fn a_plugin_that_says_nothing_of_its_requests_is_held() {
    let home = Home::new("plugin");
    let plugin = |name: &str, code: &str| {
        let module = name.replace('.', "_");
        let dir = home.dir.join("data/plugins").join(name);
        std::fs::create_dir_all(dir.join("src").join(&module)).unwrap();
        let manifest = json!({
            "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "", "sdk": ">=0.1, <0.2", "manifest_hash": "",
            "environment": {"kind": "python", "python": "3.13", "group": name},
            "nodes": [{"id": "Call", "version": "1.0", "title": "Call", "category": "t", "inputs": [], "outputs": [{"name": "text", "ty": "String"}],
                "implementations": [{"worker": "python", "entry": format!("{module}.nodes:call")}]}]
        });
        std::fs::write(dir.join("graft-plugin.json"), manifest.to_string()).unwrap();
        std::fs::write(dir.join("src").join(&module).join("nodes.py"), code).unwrap();
        std::fs::write(
            dir.join("pyproject.toml"),
            "[project]\nname = \"x\"\nversion = \"0\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("uv.lock"), "version = 1\n").unwrap();
    };
    plugin("acme.calls", "import graft as g\nimport requests\n");
    plugin("acme.plain", "import graft as g\n");
    let engine = home.engine();
    let nodes = |name: &str| json!({"call": {"type": format!("{name}@1.0/Call"), "inputs": {}}, "after": show("call:text"), "beside": show("text:text"), "text": text("x")});
    let requests = Hold {
        requests: true,
        files: false,
    };
    let snap = end(&engine, run(nodes("acme.calls"), json!({}), requests)).remove(0);
    assert_eq!(
        (snap.status, held(&snap)),
        (JobStatus::Succeeded, vec!["call"])
    );
    let why = &snap.held[0].why;
    assert!(
        why.contains("acme.calls") && why.contains("network") && why.contains("nodes.py:2"),
        "{why}"
    );
    assert_eq!(snap.outputs.len(), 1, "what is beside it ran");

    let plain = run(nodes("acme.plain"), json!({}), requests);
    let refused = engine.handle().block_on(engine.run(plain)).unwrap_err();
    let said = refused.to_string();
    assert!(
        said.contains("acme.plain") && said.contains("not set up"),
        "{said}"
    );
    assert!(
        !home.dir.join("data/envs").exists()
            || std::fs::read_dir(home.dir.join("data/envs"))
                .unwrap()
                .next()
                .is_none()
    );
}
