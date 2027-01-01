//! Runs with other values, and previews of ports: what they give, what they leave alone, and what is refused.

use crate::{
    ApprovalKind, CoreError, DocSource, EngineApi as _, GraphSource, JobId, RunRequest, RunTargets,
    RunsAction, RunsControl, RunsQuestion, SetSeed, ValueSet, ValueSets,
    local::{
        LocalEngine,
        previews::ports,
        runs::tests::{Home, codex, request},
    },
};
use graft_engine::{JobSnapshot, OutputKind};
use graft_graph::{Hold, Origin};
use serde_json::{Value, json};

fn sets(all: Value, seed: SetSeed) -> ValueSets {
    let sets: Vec<ValueSet> = serde_json::from_value(all).unwrap();
    ValueSets { sets, seed }
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": from}}})
}

fn join(a: Value, b: Value) -> Value {
    json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": a, "parts.1": b}})
}

fn pick(mode: &str) -> Value {
    json!({"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "{0|1|2|3|4|5|6|7|8|9}".repeat(8)},
        "seed": {"value": {"mode": mode, "value": 7}}}})
}

/// The text each run shows.
fn texts(ends: &[JobSnapshot]) -> Vec<String> {
    let text = |s: &JobSnapshot| {
        assert!(s.error.is_none(), "{:?}", s.error);
        s.outputs[0].text.clone().unwrap()
    };
    ends.iter().map(text).collect()
}

async fn run(home: &Home, request: RunRequest) -> Vec<JobSnapshot> {
    let jobs = home.engine.run(request).await.unwrap();
    home.end(&jobs).await
}

/// What is wrong with a request that is refused.
async fn refused(home: &Home, request: RunRequest) -> String {
    match home.engine.run(request).await.unwrap_err() {
        CoreError::Invalid { diagnostics } => {
            let all = diagnostics.0.iter().map(|d| d.message.clone());
            all.collect::<Vec<_>>().join("\n")
        }
        e => e.to_string(),
    }
}

/// A sweep over an open workflow: one result per set with its values, what stands before them made once, and the workflow,
/// its history and its seeds as they were.
#[tokio::test(flavor = "multi_thread")]
async fn a_sweep_leaves_the_workflow_as_it_is() {
    let home = Home::new("sweep", false);
    let nodes = json!({"send": home.send(json!({"value": "/base"})), "pick": pick("increment"),
        "join": join(json!({"from": "send:text"}), json!({"value": "!"})), "show": show("join:text"), "seen": show("pick:text")});
    let path = home.file(&request("Fox", nodes, json!({}), codex()));
    let engine: &LocalEngine = &home.engine;
    let doc = engine
        .open_document(DocSource::Path { path })
        .await
        .unwrap();
    let before = engine.get_graph(doc.clone()).await.unwrap();
    let one = |values| RunRequest {
        source: GraphSource::Doc { doc: doc.clone() },
        values,
        ..request("", json!({}), json!({}), Origin::Ui)
    };
    let values = json!([{"join:parts.1": "a"}, {"join:parts.1": "b"}, {"join:parts.1": "c"}]);
    let ends = run(&home, one(sets(values, SetSeed::Same))).await;
    let shown = |s: &JobSnapshot, node: &str| {
        let of = s.outputs.iter().find(|o| o.node == node);
        of.and_then(|o| o.text.clone()).unwrap()
    };
    let all: Vec<String> = ends.iter().map(|s| shown(s, "show")).collect();
    assert_eq!(all, ["oka", "okb", "okc"]);
    assert_eq!(home.asked(), ["/base"], "once for all three");
    for (end, last) in ends.iter().zip(["a", "b", "c"]) {
        assert_eq!(end.values["join:parts.1"], last);
        let made = engine.runtime.manifest(&end.job).unwrap();
        assert_eq!(made.values, end.values);
        assert_eq!(
            made.graph["nodes"]["join"]["inputs"]["parts.1"]["value"],
            last
        );
        assert_eq!(shown(end, "seen"), shown(&ends[0], "seen"), "one seed");
    }
    let after = engine.get_graph(doc.clone()).await.unwrap();
    assert_eq!(after, before);
    assert!(
        engine
            .undo(doc.clone(), Origin::Ui)
            .await
            .unwrap()
            .is_none(),
        "nothing to undo"
    );
    // The next run of the workflow has the seed the sweep had: none was used up.
    let next = run(&home, one(ValueSets::default())).await;
    assert_eq!(shown(&next[0], "seen"), shown(&ends[0], "seen"));
    let next = run(&home, one(ValueSets::default())).await;
    assert_ne!(shown(&next[0], "seen"), shown(&ends[0], "seen"));
}

/// `same`: one draw for each round; `each`: one for each run. A seed that a set names is its own.
#[tokio::test(flavor = "multi_thread")]
async fn the_sets_of_a_round_share_their_seeds() {
    let home = Home::new("seeds", false);
    for mode in ["random", "increment"] {
        let nodes = json!({"pick": pick(mode), "join": join(json!({"from": "pick:text"}), json!({"value": ""})), "show": show("join:text")});
        let all = json!([{"join:parts.1": "a"}, {"join:parts.1": "b"}, {"join:parts.1": "c", "pick:seed": 99}]);
        let of = |seed| RunRequest {
            count: 2,
            values: sets(all.clone(), seed),
            ..request(mode, nodes.clone(), json!({}), codex())
        };
        let plain = |text: &String| text[..text.len() - 1].to_owned();
        let same: Vec<String> = texts(&run(&home, of(SetSeed::Same)).await)
            .iter()
            .map(plain)
            .collect();
        assert_eq!(same[0], same[1], "{mode}");
        assert_eq!(same[3], same[4], "{mode}");
        assert_ne!(same[0], same[3], "{mode}: another round, another seed");
        assert_eq!(same[2], same[5], "{mode}: its own seed");
        assert_ne!(same[0], same[2], "{mode}");
        let each: Vec<String> = texts(&run(&home, of(SetSeed::Each)).await)
            .iter()
            .map(plain)
            .collect();
        let different: std::collections::BTreeSet<&String> = [0, 1, 3, 4].map(|n| &each[n]).into();
        assert_eq!(different.len(), 4, "{mode}: {each:?}");
        assert_eq!(each[2], same[2], "{mode}");
    }
}

/// One wrong set refuses all of them, and says which it is.
#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_set_queues_nothing() {
    let home = Home::new("wrong", false);
    let call = json!({"type": "@sub/sg_1", "inputs": {}});
    let inside = json!({"sg_1": {"title": "s", "inputs": [], "outputs": [{"name": "out", "type": "String", "from": "word:text"}],
        "nodes": {"word": join(json!({"value": "x"}), json!({"value": "y"}))}}});
    let math = json!({"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "a"}, "seed": {"value": {"mode": "fixed", "value": 1}}}});
    let nodes =
        json!({"call_1": call, "math": math, "show": show("call_1:out"), "two": show("math:text")});
    let good = json!({"math:text": "b"});
    for (bad, says) in [
        (json!({"nobody:text": "b"}), "nobody"),
        (
            json!({"math:words": "b"}),
            "has no input words. It has: text",
        ),
        (json!({"math:seed": "many"}), "seed"),
        (json!({"math": "b"}), "names no input"),
        (json!({"sg_2/word:parts.0": "b"}), "no subgraph sg_2"),
        (
            json!({"call_1/word:parts.0": "b"}),
            "Write sg_1/word:parts.0",
        ),
        (json!({"sg_1/nobody:parts.0": "b"}), "nobody"),
    ] {
        let request = RunRequest {
            values: sets(json!([good, bad]), SetSeed::Same),
            ..request("wrong", nodes.clone(), inside.clone(), codex())
        };
        let said = refused(&home, request).await;
        assert!(
            said.contains("set 2") && said.contains(says),
            "{bad}: {said}"
        );
    }
    let many = |n: usize, count| RunRequest {
        count,
        values: sets(json!(vec![good.clone(); n]), SetSeed::Same),
        ..request("wrong", nodes.clone(), inside.clone(), codex())
    };
    assert!(refused(&home, many(65, 1)).await.contains("64 at most"));
    assert!(refused(&home, many(64, 200)).await.contains("12800 runs"));
    assert!(home.engine.runtime.runs().is_empty());
}

/// A value inside a subgraph holds for every call, and is in the record.
#[tokio::test(flavor = "multi_thread")]
async fn a_value_inside_a_subgraph_holds_for_every_call() {
    let home = Home::new("inside", false);
    let call = |word: &str| json!({"type": "@sub/sg_1", "inputs": {"word": {"value": word}}});
    let inside = json!({"sg_1": {"title": "s", "inputs": [{"name": "word", "type": "String"}],
        "outputs": [{"name": "out", "type": "String", "from": "add:text"}],
        "nodes": {"add": join(json!({"from": "$in:word"}), json!({"value": "-"}))}}});
    let nodes = json!({"one": call("1"), "two": call("2"), "both": join(json!({"from": "one:out"}), json!({"from": "two:out"})), "show": show("both:text")});
    let values = json!([{"sg_1/add:parts.1": "+"}, {"one:word": "0", "sg_1/add:parts.1": "*"}, {}]);
    let request = RunRequest {
        values: sets(values, SetSeed::Same),
        ..request("inside", nodes, inside, codex())
    };
    let ends = run(&home, request).await;
    assert_eq!(texts(&ends), ["1+2+", "0*2*", "1-2-"]);
    let made = home.engine.runtime.manifest(&ends[0].job).unwrap();
    assert_eq!(
        made.graph["subgraphs"]["sg_1"]["nodes"]["add"]["inputs"]["parts.1"]["value"],
        "+"
    );
}

/// A port as a target: its value is shown under the node's own name, nothing else runs and nothing is saved.
#[tokio::test(flavor = "multi_thread")]
async fn a_port_is_previewed_wherever_it_is() {
    let home = Home::new("ports", false);
    let call = |word: &str| json!({"type": "@sub/sg_1", "inputs": {"word": {"value": word}}});
    let inside = json!({"sg_1": {"title": "s", "inputs": [{"name": "word", "type": "String"}],
        "outputs": [{"name": "out", "type": "String", "from": "more:text"}],
        "nodes": {"add": join(json!({"from": "$in:word"}), json!({"value": "-"})), "more": join(json!({"from": "add:text"}), json!({"value": "!"}))}}});
    let nodes = json!({"one": call("1"), "two": call("2"), "preview_one": show("one:out"), "send": home.send(json!({"value": "/no"})),
        "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": "a"}, "items.1": {"from": "two:out"}}}});
    let ports_of = |all: &[&str]| RunRequest {
        targets: RunTargets::Nodes(all.iter().map(|t| (*t).to_owned()).collect()),
        ..request("ports", nodes.clone(), inside.clone(), codex())
    };
    let end = run(&home, ports_of(&["one:out", "two/add:text", "list:list"]))
        .await
        .remove(0);
    let mut shown: Vec<(&str, &str, u32, &str)> = (end.outputs.iter())
        .map(|o| {
            (
                o.node.as_str(),
                o.port.as_str(),
                o.index,
                o.text.as_deref().unwrap_or(""),
            )
        })
        .collect();
    shown.sort();
    assert_eq!(
        shown,
        [
            ("list", "list", 0, "a"),
            ("list", "list", 1, "2-!"),
            ("one", "out", 0, "1-!"),
            ("two/add", "text", 0, "2-")
        ]
    );
    assert!(end.outputs.iter().all(|o| o.kind == OutputKind::Preview));
    assert!(home.asked().is_empty() && home.saved() == 0);
    // The same from the cache, and the same text shown by a node of the workflow: each under its own name.
    let again = run(&home, ports_of(&["one:out", "two/add:text", "list:list"]))
        .await
        .remove(0);
    let names = |s: &JobSnapshot| {
        let mut all: Vec<_> = s
            .outputs
            .iter()
            .map(|o| (o.node.clone(), o.port.clone(), o.text.clone()))
            .collect();
        all.sort();
        all
    };
    assert_eq!(names(&again), names(&end));
    for (target, node) in [
        ("preview_one", "preview_one"),
        ("one:out", "one"),
        ("one/more:text", "one/more"),
    ] {
        let end = run(&home, ports_of(&[target])).await.remove(0);
        assert_eq!(
            (end.outputs.len(), end.outputs[0].node.as_str()),
            (1, node),
            "{target}"
        );
    }
    // The record has the workflow as it is.
    let made = home.engine.runtime.manifest(&end.job).unwrap().graph;
    assert_eq!(made["nodes"].as_object().unwrap().len(), 5);
    assert_eq!(
        made["subgraphs"]["sg_1"]["nodes"]
            .as_object()
            .unwrap()
            .len(),
        2
    );

    for (bad, says) in [
        ("nobody:text", "nobody"),
        ("one:text", "has no output text. It gives: out"),
        ("sg_1/add:text", "call_1/node:port"),
        ("send/x:text", "no call of a subgraph"),
    ] {
        let said = refused(&home, ports_of(&[bad])).await;
        assert!(said.contains(says), "{bad}: {said}");
    }
    let many = RunTargets::Nodes((0..10).map(|n| format!("n{n}:x")).collect());
    assert!(ports(&many).is_err_and(|e| e.to_string().contains("9 at most")));
    // Nodes and ports at once, with sets, held: only previews.
    let both = RunRequest {
        hold: Hold {
            requests: true,
            files: true,
        },
        values: sets(json!([{"one:word": "7"}, {"one:word": "8"}]), SetSeed::Same),
        ..ports_of(&["preview_one", "one/more:text"])
    };
    let ends = run(&home, both).await;
    for (end, word) in ends.iter().zip(["7-!", "8-!"]) {
        assert_eq!(end.outputs.len(), 2);
        assert!(end.outputs.iter().all(|o| o.text.as_deref() == Some(word)));
    }
}

/// What a list shows, one element after the other, is there again when the run is from the cache.
#[tokio::test(flavor = "multi_thread")]
async fn the_previews_of_a_list_are_there_in_the_second_run_too() {
    let home = Home::new("twice", false);
    let list = json!({"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": "a"}, "items.1": {"value": "b"}}});
    let nodes = json!({"list": list, "show": show("list:list")});
    for time in ["first", "second"] {
        let end = run(&home, request("twice", nodes.clone(), json!({}), codex())).await;
        let texts: Vec<Option<&str>> = end[0].outputs.iter().map(|o| o.text.as_deref()).collect();
        assert_eq!(texts, [Some("a"), Some("b")], "{time}");
    }
}

/// What shows a value fits its type, with Graft's own nodes.
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_a_sound_and_a_film_have_their_own_previews() {
    let home = Home::new("types", false);
    let engine = &home.engine;
    let file = |name: &str| json!({"value": {"path": home.some_file(name)}});
    let nodes = json!({
        "look": {"type": "graft.core@1.0/LoadImage", "inputs": {"file": file("a.png")}},
        "film": {"type": "graft.media@1.0/LoadVideoClip", "inputs": {"file": file("a.mp4")}},
    });
    let source = request("types", nodes, json!({}), codex()).source;
    let source = engine.source_graph(&source).unwrap();
    for (port, ty) in [
        ("look:image", "PreviewImage"),
        ("look:mask", "PreviewMask"),
        ("film:video", "PreviewVideoClip"),
    ] {
        let parts = crate::local::run::RunRequestParts::plain(&RunTargets::AllOutputs);
        let input = engine.compile_input(source.clone(), &parts).unwrap();
        match engine.previews(&input, &[port]).await {
            Ok(found) => assert_eq!(found.types(), [ty], "{port}"),
            Err(e) => panic!("{port}: {e}"),
        }
    }
}

/// A run of a sweep that failed keeps its values and its seed when it is made again, also from the kept request.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_run_of_a_sweep_is_made_again_with_its_values() {
    let home = Home::new("again", false);
    home.answer_with(500);
    let nodes = json!({"pick": pick("random"), "path": join(json!({"value": "/"}), json!({"from": "pick:text"})),
        "send": home.send(json!({"from": "path:text"}))});
    let request = RunRequest {
        values: sets(
            json!([{"path:parts.0": "/a"}, {"path:parts.0": "/b"}]),
            SetSeed::Same,
        ),
        ..request("again", nodes, json!({}), Origin::Ui)
    };
    let jobs = home.engine.run(request).await.unwrap();
    home.end(&jobs).await;
    let first = home.asked();
    assert_eq!(first[0][2..], first[1][2..], "one seed");
    let kept = home.engine.keep_run(&jobs[1]).unwrap().unwrap();
    home.answer_with(200);
    home.engine.resume_queue().await;
    let retry = RunsControl {
        action: RunsAction::Retry,
        jobs: vec![crate::RunRef::Batch(jobs[0].clone())],
        state: None,
        origin: Origin::Ui,
    };
    let done = home.engine.control_runs(retry).await.unwrap();
    let ends = home.end(&done.new).await;
    assert_eq!(home.asked(), first);
    assert_eq!(ends[1].values["path:parts.0"], "/b");
    let kept: Vec<JobId> = home.engine.run_again(vec![kept]).await.unwrap();
    assert_eq!(home.end(&kept).await[0].values, ends[1].values);
}

/// More than eight runs with one call of the Assistant are a question; of an MCP client, as before, not.
#[tokio::test(flavor = "multi_thread")]
async fn the_assistant_asks_before_it_starts_many_runs() {
    let home = Home::new("many", true);
    let assistant = Origin::Mcp {
        client: crate::ASSISTANT.into(),
    };
    let nodes =
        json!({"a": join(json!({"value": "x"}), json!({"value": "y"})), "show": show("a:text")});
    let of = |n: usize, count, origin: &Origin| RunRequest {
        count,
        values: sets(json!(vec![json!({"a:parts.0": "z"}); n]), SetSeed::Same),
        ..request("many", nodes.clone(), json!({}), origin.clone())
    };
    assert_eq!(
        home.engine.run(of(4, 2, &assistant)).await.unwrap().len(),
        8
    );
    let (said, kind) = home
        .answered(false, home.engine.run(of(3, 3, &assistant)))
        .await;
    assert!(matches!(said, Err(CoreError::Denied { .. })));
    let ApprovalKind::Runs {
        action,
        count,
        workflow,
    } = kind
    else {
        panic!("{kind:?}")
    };
    assert_eq!(
        (action, count, workflow.as_str()),
        (RunsQuestion::Start, 9, "many")
    );
    assert_eq!(home.engine.runtime.runs().len(), 8);
    let (said, _) = home
        .answered(true, home.engine.run(of(3, 3, &assistant)))
        .await;
    assert_eq!(said.unwrap().len(), 9);
    assert_eq!(home.engine.run(of(3, 3, &codex())).await.unwrap().len(), 9);
}
