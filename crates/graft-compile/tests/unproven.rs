//! What a compile says of a run before it is made: what runs, what does not and why, and what only the run can show.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::{GraphDoc, Scope};
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use graft_types::NodeId;
use serde_json::{Value, json};
use std::path::PathBuf;
use support::{Models, Specs};

fn repo(path: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.join(path)
}

fn examined(nodes: Value, subgraphs: Value, targets: Targets) -> Examined {
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    let specs = Specs {
        registry: NodeRegistry::load(builtin, &[repo("python/plugins")]).unwrap(),
    };
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "subgraphs": subgraphs});
    let doc = GraphDoc::load(&doc.to_string()).unwrap();
    let opts = CompileOptions {
        targets,
        inputs: Default::default(),
        set: Default::default(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![])),
        impl_hashes: &specs.impl_hashes(),
        environments: &specs.environments(),
    };
    examine(&doc, &specs, &opts, &NoAssets)
}

fn picture(file: &str) -> Value {
    json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": file}}}})
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": from}}})
}

const FOX: &str = "input/fox.jpg";

fn why<'a>(e: &'a Examined, node: &str) -> &'a str {
    let found = e.not_run.iter().find(|n| n.node == node);
    &found
        .unwrap_or_else(|| panic!("{node} in {:?}", e.not_run))
        .why
}

#[test]
fn it_says_what_runs_and_why_the_rest_does_not() {
    let mut muted = picture(FOX);
    muted["mode"] = "muted".into();
    let nodes = json!({
        "n_index": {"type": "graft.std@1.0/Math", "inputs": {"a": {"value": 0}}},
        "n_zero": picture(FOX), "n_one": picture(FOX),
        "n_big": {"type": "graft.core@1.0/ImageScale", "inputs": {"image": {"from": "n_one:image"}}},
        "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"from": "n_index:int"}, "values.0": {"from": "n_zero:image"}, "values.1": {"from": "n_big:image"}}},
        "n_show": show("n_sw:value"),
        "n_idle": picture(FOX),
        "n_quiet": muted, "n_after": show("n_quiet:image"),
    });
    let e = examined(nodes, json!({}), Targets::AllOutputs);
    assert!(e.plan.is_ok() && e.unproven.is_empty(), "{:?}", e.unproven);
    assert_eq!(e.runs, ["n_index", "n_zero", "n_sw", "n_show"]);
    assert_eq!(why(&e, "n_big"), "not used now: n_sw takes values.0");
    assert_eq!(why(&e, "n_one"), "not used now: n_sw takes values.0");
    assert_eq!(why(&e, "n_idle"), "no output of this run needs it");
    assert_eq!(why(&e, "n_quiet"), "it is muted");
    assert_eq!(why(&e, "n_after"), "what it needs is muted");
    assert_eq!(e.not_run.len(), 5);
    let root = Scope::Root;
    assert!(e.takes(&root, &NodeId::new("n_zero")) && !e.takes(&root, &NodeId::new("n_one")));
    assert_eq!(
        e.left(&root, &NodeId::new("n_big"), None),
        Some("n_sw takes values.0")
    );
}

/// An index of the run: the empty and the broken inputs it could pick are named, at the root and in each call once.
#[test]
fn what_the_run_decides_is_named() {
    let inner = json!({
        "n_zero": picture(FOX), "n_bad": picture("input/not-there.png"),
        "n_info": {"type": "graft.core@1.0/ImageInfo", "inputs": {"image": {"from": "n_zero:image"}}},
        "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"from": "n_info:batch"}, "values.0": {"from": "n_zero:image"}, "values.1": {"value": null}, "values.2": {"from": "n_bad:image"}}},
    });
    let call = json!({"type": "@sub/sg_p", "inputs": {}});
    let sub = json!({"sg_p": {"title": "P", "inputs": [], "nodes": inner, "outputs": [{"name": "out", "type": "Image", "from": "n_sw:value"}]}});
    let calls = json!({"n_a": call, "n_b": call, "n_x": show("n_a:out"), "n_y": show("n_b:out")});
    let mut root = inner.clone();
    root["n_show"] = show("n_sw:value");
    for (nodes, subgraphs) in [(root, json!({})), (calls, sub)] {
        let e = examined(nodes, subgraphs, Targets::AllOutputs);
        let [one] = e.unproven.as_slice() else {
            panic!("{:?}", e.unproven)
        };
        assert_eq!(one.node.as_str(), "n_sw");
        assert_eq!(one.would_fail, ["values.1", "values.2"]);
        assert!(
            one.why
                .contains("which input is taken is decided in the run"),
            "{}",
            one.why
        );
    }
}

/// A seed that moves on gives another index next time.
#[test]
fn a_drawn_index_proves_nothing_for_the_next_run() {
    let nodes = |mode: &str| {
        json!({
            "n_seed": {"type": "graft.std@1.0/Seed", "inputs": {"seed": {"value": {"mode": mode, "value": 0}}}},
            "n_zero": picture(FOX), "n_bad": picture("input/not-there.png"),
            "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"from": "n_seed:seed"}, "values.0": {"from": "n_zero:image"}, "values.1": {"from": "n_bad:image"}}},
            "n_show": show("n_sw:value"),
        })
    };
    let fixed = examined(nodes("fixed"), json!({}), Targets::AllOutputs);
    assert!(fixed.plan.is_ok() && fixed.unproven.is_empty());
    let next = examined(nodes("increment"), json!({}), Targets::AllOutputs);
    assert!(next.plan.is_ok(), "{:?}", next.plan.err());
    assert_eq!(next.unproven.len(), 1);
    assert_eq!(next.unproven[0].would_fail, ["values.1"]);
}

/// The body an If does not enter, and one whose condition only the run knows.
#[test]
fn an_if_names_its_branch() {
    let body = |file: &str| {
        json!({"title": "B", "inputs": [], "nodes": {"n_in": picture(file)},
        "outputs": [{"name": "out", "type": "Image", "from": "n_in:image"}]})
    };
    let subs = json!({"sg_yes": body(FOX), "sg_no": body("input/not-there.png")});
    let nodes = |cond: Value| {
        json!({
            "n_zero": picture(FOX),
            "n_info": {"type": "graft.core@1.0/ImageInfo", "inputs": {"image": {"from": "n_zero:image"}}},
            "n_many": {"type": "graft.std@1.0/Compare", "inputs": {"op": {"value": "gt"}, "a": {"from": "n_info:batch"}, "b": {"value": 1}}},
            "n_if": {"type": "graft.flow@1.0/If", "inputs": {"cond": cond}, "props": {"then": "sg_yes", "else": "sg_no"}},
            "n_show": show("n_if:out"),
        })
    };
    let yes = examined(
        nodes(json!({"value": true})),
        subs.clone(),
        Targets::AllOutputs,
    );
    assert!(
        yes.plan.is_ok() && yes.unproven.is_empty(),
        "{:?}",
        yes.plan.err()
    );
    assert_eq!(
        why(&yes, "n_if/else"),
        "not used now: n_if takes its then branch"
    );
    let no = Scope::Subgraph(graft_types::SubgraphId::new("sg_no"));
    assert_eq!(
        yes.left(&no, &NodeId::new("n_in"), None),
        Some("n_if takes its then branch")
    );
    assert_eq!(yes.runs, ["n_if", "n_if/then/n_in", "n_show"]);

    let open = examined(
        nodes(json!({"from": "n_many:result"})),
        subs,
        Targets::AllOutputs,
    );
    assert!(open.plan.is_err(), "a branch the run can take is broken");
    assert_eq!(open.unproven[0].node.as_str(), "n_if");
    assert_eq!(open.unproven[0].would_fail, ["else"]);
}

/// A run of some nodes is judged by what they need; an empty input of a switch that is asked for itself counts.
#[test]
fn targets_are_judged_alone() {
    let nodes = json!({
        "n_zero": picture(FOX), "n_bad": picture("input/not-there.png"),
        "n_show": show("n_zero:image"), "n_broken": show("n_bad:image"),
        "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"value": 1}, "values.0": {"from": "n_zero:image"}}},
    });
    let of = |node: &str| {
        examined(
            nodes.clone(),
            json!({}),
            Targets::Nodes(vec![NodePath(node.into())]),
        )
    };
    let good = of("n_show");
    assert!(good.plan.is_ok());
    assert_eq!(good.runs, ["n_zero", "n_show"]);
    assert_eq!(why(&good, "n_broken"), "no output of this run needs it");
    let codes = |e: Examined| -> Vec<String> {
        let found = e.plan.err().expect("it is refused");
        found.0.into_iter().map(|d| d.code).collect()
    };
    assert_eq!(codes(of("n_broken")), ["file.missing"]);
    assert_eq!(codes(of("n_sw")), ["fold.failed"]);
}

/// A problem that only one call of a subgraph has says which.
#[test]
fn a_problem_of_one_call_names_it() {
    let sub = json!({"sg_p": {"title": "P", "inputs": [{"name": "file", "type": "File<image/*>"}],
        "nodes": {"n_load": {"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"from": "$in:file"}}}},
        "outputs": [{"name": "out", "type": "Image", "from": "n_load:image"}]}});
    let call =
        |file: &str| json!({"type": "@sub/sg_p", "inputs": {"file": {"value": {"path": file}}}});
    let nodes = json!({"n_a": call(FOX), "n_b": call("input/not-there.png"), "n_x": show("n_a:out"), "n_y": show("n_b:out")});
    let e = examined(nodes, sub, Targets::AllOutputs);
    let found = e.plan.err().expect("it is refused").0;
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].hint.as_deref(), Some("Only in the call n_b"));
}
