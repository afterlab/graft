use super::*;
use crate::{Config, EngineApi as _};
use graft_graph::{Hold, summarize};
use serde_json::{Value, json};

struct Home(std::path::PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn check(engine: &LocalEngine, nodes: Value) -> RunCheck {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "check", "nodes": nodes});
    let graph = serde_json::from_value(graph).unwrap();
    let source = GraphSource::Graph { graph };
    engine.handle().block_on(engine.check_run(&source)).unwrap()
}

fn engine(name: &str) -> (Home, Arc<LocalEngine>) {
    let dir = std::env::temp_dir().join(format!("graft-check-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let home = Home(dir);
    let config = Config {
        data_dir: home.0.join("data"),
        outputs_dir: home.0.join("outputs"),
        ..Config::defaults()
    };
    (home, LocalEngine::start(config, true).unwrap())
}

#[test]
fn it_says_whether_runs_differ() {
    let (_home, engine) = engine("differ");
    let text = |seed: Value| {
        json!({
            "words": {"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "{a|b|c|d}"}, "seed": {"value": seed}}},
            "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:text"}}}
        })
    };
    let varies = |mode: &str| check(&engine, text(json!({"mode": mode, "value": 7}))).varies;
    assert_eq!(varies("random"), Some(true));
    assert_eq!(varies("increment"), Some(true));
    assert_eq!(varies("fixed"), Some(false));
    // A seed that reaches no output varies nothing that is made.
    let mut nodes = text(json!({"mode": "random", "value": 7}));
    nodes["show"]["inputs"]["text"] = json!({"value": "the same"});
    assert_eq!(check(&engine, nodes).varies, Some(false));
    // A site may answer something else each time.
    let ask = json!({"ask": {"type": "graft.std@1.0/HttpRequest", "inputs": {
        "url": {"value": "http://127.0.0.1:9"}, "method": {"value": "GET"}, "body": {"value": "none"}}}});
    assert_eq!(check(&engine, ask).varies, None);
    // Nothing was queued and no seed has moved on.
    assert!(engine.runtime().jobs().is_empty());

    let gone = check(
        &engine,
        json!({"x": {"type": "graft.std@1.0/NoSuchNode", "inputs": {}}}),
    );
    assert!(gone.varies.is_none() && !gone.diagnostics.0.is_empty());
}

fn graph_of(nodes: Value, subgraphs: Value) -> GraphDoc {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "check", "nodes": nodes, "subgraphs": subgraphs});
    GraphDoc::load(&graph.to_string()).unwrap()
}

fn asked(graph: &GraphDoc, level: Option<CheckLevel>, targets: &[&str]) -> CheckRequest {
    CheckRequest {
        source: GraphSource::Graph {
            graph: graph.clone(),
        },
        level,
        targets: match targets {
            [] => RunTargets::AllOutputs,
            some => RunTargets::Nodes(some.iter().map(ToString::to_string).collect()),
        },
        hold: Default::default(),
    }
}

fn at(
    engine: &LocalEngine,
    graph: &GraphDoc,
    level: Option<CheckLevel>,
    targets: &[&str],
) -> CheckReport {
    let req = asked(graph, level, targets);
    engine
        .handle()
        .block_on(engine.check_by_level(req))
        .unwrap()
}

fn picture(file: &str) -> Value {
    json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": file}}}})
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": from}}})
}

fn fox() -> Value {
    picture(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/input/fox.jpg"
    ))
}

const LEVELS: [CheckLevel; 4] = [
    CheckLevel::Structural,
    CheckLevel::Semantic,
    CheckLevel::Execution,
    CheckLevel::Resource,
];

/// Each fault shows from the level on that proves it, and every level holds the ones before it.
#[test]
fn a_level_tells_what_it_proves() {
    let (_home, engine) = engine("levels");
    let switch = |index: Value, one: Value| json!({"type": "graft.std@1.0/Switch", "inputs": {"index": index, "values.0": {"from": "n_fox:image"}, "values.1": one}});
    let empty = json!({"value": null});
    let info =
        json!({"type": "graft.core@1.0/ImageInfo", "inputs": {"image": {"from": "n_fox:image"}}});
    let scale = |inputs: Value| json!({"type": "graft.core@1.0/ImageScale", "inputs": inputs});
    let vae = json!({"type": "graft.core@1.0/LoadVAE", "inputs": {"vae": {"value": {"kind": "vae", "name": "gone.safetensors", "arch": "sdxl"}}}});
    let mut off = fox();
    off["mode"] = "bypass".into();
    // The nodes besides n_fox, what is shown, the code, its severity, and the first level that tells it.
    let cases: Vec<(&str, Value, &str, &str, Severity, CheckLevel)> = vec![
        (
            "a link from nowhere",
            json!({"n_x": scale(json!({"image": {"from": "n_gone:image"}}))}),
            "n_x:image",
            "node.unknown",
            Severity::Error,
            CheckLevel::Structural,
        ),
        (
            "a wrong type",
            json!({"n_x": scale(json!({"image": {"from": "n_fox:mask"}}))}),
            "n_x:image",
            "type.mismatch",
            Severity::Error,
            CheckLevel::Structural,
        ),
        (
            "an unknown node",
            json!({"n_x": {"type": "graft.nobody@1.0/No", "inputs": {}}}),
            "n_x:image",
            "node.unknown",
            Severity::Error,
            CheckLevel::Structural,
        ),
        (
            "nothing linked",
            json!({"n_x": scale(json!({}))}),
            "n_x:image",
            "input.required",
            Severity::Error,
            CheckLevel::Semantic,
        ),
        (
            "a number too small",
            json!({"n_x": scale(json!({"image": {"from": "n_fox:image"}, "width": {"value": -5}}))}),
            "n_x:image",
            "input.range",
            Severity::Error,
            CheckLevel::Semantic,
        ),
        (
            "no such choice",
            json!({"n_x": scale(json!({"image": {"from": "n_fox:image"}, "mode": {"value": "sideways"}}))}),
            "n_x:image",
            "input.choice",
            Severity::Error,
            CheckLevel::Semantic,
        ),
        (
            "a switch on an empty input",
            json!({"n_x": switch(json!({"value": 1}), empty.clone())}),
            "n_x:value",
            "fold.failed",
            Severity::Error,
            CheckLevel::Semantic,
        ),
        (
            "a switch on a bypassed source",
            json!({"n_off": off, "n_x": switch(json!({"value": 1}), json!({"from": "n_off:image"}))}),
            "n_x:value",
            "fold.failed",
            Severity::Error,
            CheckLevel::Semantic,
        ),
        (
            "an index of the run",
            json!({"n_info": info, "n_x": switch(json!({"from": "n_info:batch"}), empty)}),
            "n_x:value",
            "input.empty",
            Severity::Warning,
            CheckLevel::Semantic,
        ),
        (
            "a model that is not there",
            json!({"n_x": vae}),
            "n_x:vae",
            "model.missing",
            Severity::Error,
            CheckLevel::Execution,
        ),
        (
            "a file that is not there",
            json!({"n_x": picture("gone.png")}),
            "n_x:image",
            "file.missing",
            Severity::Error,
            CheckLevel::Execution,
        ),
    ];
    for (name, mut nodes, out, code, severity, from) in cases {
        nodes["n_fox"] = fox();
        nodes["n_show"] = show(out);
        nodes["n_also"] = show("n_fox:image");
        let graph = graph_of(nodes, json!({}));
        let mut before: Vec<String> = Vec::new();
        for level in LEVELS {
            let found = at(&engine, &graph, Some(level), &[]);
            let ids: Vec<String> = found
                .problems
                .0
                .iter()
                .map(|d| d.id.clone().unwrap())
                .collect();
            let hit = found.problems.0.iter().find(|d| d.code == code);
            println!("{name} | {level:?} | {}", ids.len());
            assert_eq!(
                hit.is_some(),
                level >= from,
                "{name}, {level:?}: {:?}",
                found.problems
            );
            assert!(
                hit.is_none_or(|d| d.severity == severity),
                "{name}: {hit:?}"
            );
            assert!(
                before.iter().all(|id| ids.contains(id)),
                "{name}, {level:?}"
            );
            assert_eq!(found.path.is_some(), level >= CheckLevel::Execution);
            let stops = found.path.map(|p| p.missing).unwrap_or_default();
            if level >= CheckLevel::Execution {
                assert_eq!(!stops.is_empty(), severity == Severity::Error, "{name}");
            }
            let run_time = name == "an index of the run" && level >= CheckLevel::Execution;
            assert_eq!(
                found.unproven.len(),
                usize::from(run_time),
                "{name}: {:?}",
                found.unproven
            );
            before = ids;
        }
        let all = at(&engine, &graph, None, &[]);
        assert_eq!(
            all.problems.0.len(),
            before.len(),
            "{name}: no level is every level"
        );
    }
}

/// The branch a switch leaves: a warning for the document check too, and the run is made.
#[test]
fn a_branch_that_is_not_taken_stops_no_run() {
    let (_home, engine) = engine("branch");
    let nodes = json!({
        "n_fox": fox(), "n_bad": {"type": "graft.core@1.0/ImageScale", "inputs": {"width": {"value": -5}}},
        "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"value": 0}, "values.0": {"from": "n_fox:image"}, "values.1": {"from": "n_bad:image"}}},
        "n_show": show("n_sw:value")
    });
    let graph = graph_of(nodes, json!({}));
    let found = at(&engine, &graph, None, &[]);
    assert!(!found.problems.has_errors(), "{:?}", found.problems);
    let bad = found
        .problems
        .0
        .iter()
        .filter(|d| d.node.as_ref().is_some_and(|n| n.as_str() == "n_bad"));
    let bad: Vec<_> = bad.collect();
    assert_eq!(bad.len(), 2, "{bad:?}");
    for d in bad {
        assert!(
            d.severity == Severity::Warning
                && d.message.ends_with("(not used now: n_sw takes values.0)"),
            "{d:?}"
        );
    }
    let path = found.path.unwrap();
    assert_eq!(path.runs, ["n_fox", "n_sw", "n_show"]);
    assert!(path.missing.is_empty() && path.not_run[0].node == "n_bad");
    let source = GraphSource::Graph { graph };
    assert!(
        !engine
            .handle()
            .block_on(engine.check_run(&source))
            .unwrap()
            .diagnostics
            .has_errors()
    );
}

/// Only what the asked nodes need stops them.
#[test]
fn targets_leave_the_rest_alone() {
    let (_home, engine) = engine("targets");
    let nodes = json!({"n_fox": fox(), "n_show": show("n_fox:image"),
        "n_bad": {"type": "graft.core@1.0/ImageScale", "inputs": {}}, "n_broken": show("n_bad:image")});
    let graph = graph_of(nodes, json!({}));
    assert!(at(&engine, &graph, None, &[]).problems.has_errors());
    let good = at(&engine, &graph, None, &["n_show"]);
    assert!(!good.problems.has_errors(), "{:?}", good.problems);
    assert!(
        good.problems
            .0
            .iter()
            .any(|d| d.message.contains("these targets do not need it"))
    );
    assert!(good.path.unwrap().missing.is_empty());
    let bad = at(&engine, &graph, None, &["n_broken"]);
    assert_eq!(bad.path.unwrap().missing.len(), 1);
}

/// 450 nodes in 18 subgraphs with 310 missing files, 10 missing models, 3 empty inputs and one switch on nothing.
fn large() -> GraphDoc {
    let (mut nodes, mut subgraphs) = (serde_json::Map::new(), serde_json::Map::new());
    let mut count = 0;
    for s in 0..18 {
        let mut inner = serde_json::Map::new();
        let mut items = serde_json::Map::new();
        let files = if s < 4 { 18 } else { 17 };
        for i in 0..files {
            inner.insert(format!("n_pic{i}"), picture(&format!("gone/{s}-{i}.png")));
            items.insert(
                format!("items.{i}"),
                json!({"from": format!("n_pic{i}:image")}),
            );
        }
        count += files;
        if s < 3 {
            inner.insert(
                "n_scale".into(),
                json!({"type": "graft.core@1.0/ImageScale", "inputs": {}}),
            );
            items.insert("items.90".into(), json!({"from": "n_scale:image"}));
        }
        if s == 3 {
            inner.insert("n_fox".into(), fox());
            inner.insert("n_pick".into(), json!({"type": "graft.std@1.0/Switch", "inputs": {"index": {"value": 1}, "values.0": {"from": "n_fox:image"}, "values.1": {"value": null}}}));
            items.insert("items.90".into(), json!({"from": "n_pick:value"}));
        }
        inner.insert(
            "n_all".into(),
            json!({"type": "graft.std@1.0/MakeList", "inputs": items}),
        );
        subgraphs.insert(
            format!("sg_{s}"),
            json!({"title": format!("Part {s}"), "inputs": [], "nodes": inner,
            "outputs": [{"name": "out", "type": "List<Image>", "from": "n_all:list"}]}),
        );
        nodes.insert(
            format!("n_call{s}"),
            json!({"type": format!("@sub/sg_{s}"), "inputs": {}}),
        );
        nodes.insert(format!("n_show{s}"), show(&format!("n_call{s}:out")));
    }
    assert_eq!(count, 310);
    for i in 0..10 {
        nodes.insert(format!("n_vae{i}"), json!({"type": "graft.core@1.0/LoadVAE", "inputs": {"vae": {"value": {"kind": "vae", "name": format!("gone-{i}.safetensors"), "arch": "sdxl"}}}}));
        nodes.insert(format!("n_see{i}"), show(&format!("n_vae{i}:vae")));
    }
    let inner = |s: &Value| s["nodes"].as_object().unwrap().len();
    let have = nodes.len() + subgraphs.values().map(inner).sum::<usize>();
    for i in have..450 {
        nodes.insert(
            format!("n_more{i}"),
            json!({"type": "graft.std@1.0/Math", "inputs": {}}),
        );
    }
    graph_of(nodes.into(), subgraphs.into())
}

#[test]
fn every_problem_of_a_large_workflow_is_told_once() {
    let (_home, engine) = engine("large");
    let graph = large();
    let nodes: usize = graph
        .scopes()
        .map(|s| graph.scope_nodes(&s).unwrap().len())
        .sum();
    assert_eq!(nodes, 450);
    let first = at(&engine, &graph, None, &[]);
    let errors: Vec<&Diagnostic> = first
        .problems
        .0
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    let of = |code: &str| errors.iter().filter(|d| d.code == code).count();
    assert_eq!(
        [
            of("file.missing"),
            of("model.missing"),
            of("input.required"),
            of("fold.failed"),
            errors.len()
        ],
        [310, 10, 3, 1, 324]
    );
    let ids: BTreeSet<&str> = errors.iter().map(|d| d.id.as_deref().unwrap()).collect();
    assert_eq!(ids.len(), 324);
    let mut took: Vec<_> = (0..9)
        .map(|_| {
            let began = std::time::Instant::now();
            at(&engine, &graph, None, &[]);
            began.elapsed()
        })
        .collect();
    took.sort();
    let summary = summarize(&graph, &first.problems.0, Default::default());
    let text = serde_json::to_string(&summary).unwrap();
    println!(
        "450 nodes, 324 problems: every level in {:?} (middle of 9), summary {} bytes",
        took[4],
        text.len()
    );
    println!("{text}");
    assert_eq!(summary.errors, 324);
    let groups: Vec<_> = summary
        .groups
        .iter()
        .map(|g| (g.code.as_str(), g.count, g.calls))
        .collect();
    assert_eq!(
        groups[..2],
        [("file.missing", 310, 18), ("model.missing", 10, 0)]
    );
    assert!(groups.len() == 5 && text.len() < 2_500, "{groups:?}");
    assert!(took[4].as_secs() < 2, "{took:?}");
}

/// What a run that holds something would hold, at the root and in a subgraph that is called twice: the held nodes, what
/// needs them, and the rest runs. It is told beside an error too, and nothing is queued or sent.
#[test]
fn a_check_says_what_a_run_would_hold() {
    let (_home, engine) = engine("hold");
    let send = json!({"type": "graft.std@1.0/HttpRequest", "inputs": {
        "url": {"value": "http://127.0.0.1:9"}, "method": {"value": "GET"}, "body": {"value": "none"}}});
    let text = |from: &str| json!({"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": from}}});
    let nodes = json!({
        "n_fox": fox(), "n_save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": "n_fox:image"}}},
        "n_send": send, "n_said": text("n_send:text"), "n_look": show("n_fox:image"),
        // What the compiler works out holds nothing back, and a node that runs per item is named itself.
        "n_list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"from": "n_send:text"}, "items.1": {"value": "b"}}},
        "n_each": {"type": "graft.std@1.0/StringReplace", "inputs": {"text": {"from": "n_list:list"}, "find": {"value": "a"}, "replace": {"value": "b"}}},
        "n_all": show("n_each:text"),
    });
    let held = |graph: &GraphDoc, hold: (bool, bool), targets: &[&str], level: CheckLevel| {
        let req = CheckRequest {
            hold: Hold {
                requests: hold.0,
                files: hold.1,
            },
            ..asked(graph, Some(level), targets)
        };
        engine.handle().block_on(engine.check(req)).unwrap()
    };
    let names = |path: &RunPath| -> (Vec<String>, Vec<(String, String)>, Vec<String>) {
        let held = path.held.iter().map(|h| h.node.clone()).collect();
        let not = path.not_run.iter().map(|n| (n.node.clone(), n.why.clone()));
        (held, not.collect(), path.runs.clone())
    };
    let s = |all: &[&str]| -> Vec<String> { all.iter().map(ToString::to_string).collect() };
    let in_part = |inner: &str| [format!("n_a/{inner}"), format!("n_b/{inner}")];

    let mut part = nodes.clone();
    part["n_bad"] = json!({"type": "graft.core@1.0/ImageScale", "inputs": {}});
    part["n_bad_show"] = show("n_bad:image");
    let sub = json!({"sg_part": {"title": "Part", "inputs": [], "outputs": [], "nodes": part}});
    let call = json!({"type": "@sub/sg_part", "inputs": {}});
    let root = graph_of(nodes, json!({}));
    let calls = graph_of(json!({"n_a": call, "n_b": call}), sub);

    let report = held(&root, (true, true), &[], CheckLevel::Execution);
    let path = report.path.unwrap();
    let (mut all, mut not, mut runs) = names(&path);
    (all.sort(), not.sort(), runs.sort());
    assert_eq!(all, ["n_save", "n_send"]);
    let needs = |n: &str| (n.to_owned(), "needs n_send".to_owned());
    assert_eq!(
        not,
        [
            needs("n_all"),
            needs("n_each"),
            needs("n_list"),
            needs("n_said")
        ]
    );
    assert_eq!(runs, ["n_fox", "n_look"]);
    assert_eq!(
        path.held.iter().find(|h| h.node == "n_save").unwrap().held,
        graft_graph::HeldFor::Files
    );

    // One alone, a target that is held itself, and no hold.
    let only = |hold, targets: &[&str]| {
        let path = held(&root, hold, targets, CheckLevel::Resource).path;
        names(&path.unwrap())
    };
    assert_eq!(only((false, true), &[]).0, ["n_save"]);
    let (all, not, runs) = only((true, false), &["n_said"]);
    assert_eq!((all, runs), (s(&["n_send"]), Vec::new()));
    assert!(not.contains(&needs("n_said")), "{not:?}");
    let other = |n: &(String, String)| n.1 == "no output of this run needs it";
    assert_eq!(not.iter().filter(|n| !other(n)).count(), 1, "{not:?}");
    let asked_for = held(&root, (true, true), &["n_save"], CheckLevel::Execution);
    let why = &asked_for.path.unwrap().held[0].why;
    assert_eq!(why, "This target did not run. It saves files");
    let plain = only((false, false), &[]);
    assert!(plain.0.is_empty() && plain.2.contains(&"n_save".to_owned()));
    // A level that says nothing of the run says nothing of this either.
    let low = held(&root, (true, true), &[], CheckLevel::Semantic);
    assert!(low.path.is_none());

    // In a subgraph, where an empty input stops the run besides.
    let report = held(&calls, (true, true), &[], CheckLevel::Execution);
    assert!(report.problems.has_errors());
    let path = report.path.unwrap();
    assert!(!path.missing.is_empty());
    let (held, not, runs) = names(&path);
    assert_eq!(held.len(), 4, "{held:?}");
    for path in in_part("n_save").into_iter().chain(in_part("n_send")) {
        assert!(held.contains(&path), "{path}: {held:?}");
    }
    for (call, path) in ["n_a", "n_b"].iter().zip(in_part("n_said")) {
        assert!(
            not.contains(&(path, format!("needs {call}/n_send"))),
            "{not:?}"
        );
    }
    for path in in_part("n_look") {
        assert!(runs.contains(&path), "{runs:?}");
    }
    assert!(runs.iter().all(|r| !held.contains(r)));
    assert!(engine.runtime().jobs().is_empty());
}
