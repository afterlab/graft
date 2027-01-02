//! What a model reads of a large workflow, in bytes: the goals of the plan are limits here.

use super::{
    large::large,
    tests::{App, app, ask, tools},
};
use crate::{context, fake::Step};
use graft_core::{DocSource, EngineApi as _};
use serde_json::{Value, json};

pub(super) async fn with_large(name: &str, steps: Vec<Step>) -> App {
    let mut app = app(name, steps).await;
    app.doc = app
        .engine
        .open_document(DocSource::Json { graph: large() })
        .await
        .unwrap();
    app
}

/// What each step of the newest turn read: its messages and the definitions.
fn steps(app: &App) -> Vec<usize> {
    let size = |v: Option<&Value>| v.map_or(0, |v| v.to_string().len());
    let asked = app.fake.asked();
    asked
        .iter()
        .map(|r| size(r.params.get("messages")) + size(r.params.get("tools")))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_large_workflow_costs_little() {
    let app = with_large(
        "sizes",
        vec![
            Step::call("validate_graph", json!({})),
            Step::call("get_graph", json!({})),
            Step::call("describe_node", json!({"type": "ImageScale"})),
            Step::call(
                "edit_graph",
                json!({"ops": [{"op": "set_node_title", "id": "n_call3", "title": "Third"}]}),
            ),
            Step::say("Done."),
        ],
    )
    .await;
    let s = ask(&app.talk(), "What is wrong here?").await;
    let all = steps(&app);
    assert_eq!(all.len(), 5);
    let first = app.fake.asked()[0].params["messages"][1].to_string().len();
    let definitions = serde_json::to_string(&super::definitions()).unwrap().len();
    let rules = context::RULES.trim().len();
    let five: usize = all.iter().sum();
    println!(
        "message with the block {first}, rules {rules}, definitions {definitions}, both {}",
        rules + definitions
    );
    println!("first step {}, five steps {five} {all:?}", all[0]);
    let size = |name: &str| {
        let all = tools(&s);
        let used = all.iter().find(|t| t.name == name).unwrap();
        println!("{name}: {} bytes\n{}", used.result.len(), used.result);
        used.result.len()
    };
    let (validate, graph) = (size("validate_graph"), size("get_graph"));
    for (what, is, most) in [
        ("the message with the block", first, 3_000),
        ("rules and definitions", rules + definitions, 12_776),
        ("the first step", all[0], 16_500),
        ("validate_graph", validate, 3_000),
        ("get_graph", graph, 6_000),
        ("five steps", five, 120_000),
    ] {
        assert!(is <= most, "{what}: {is} bytes, at most {most}");
    }
}
