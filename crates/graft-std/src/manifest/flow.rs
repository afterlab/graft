//! The `graft.flow` node specs. Ports other than the nodes' own come from the body subgraphs
//! (`ports_from`, `graft_graph::flow_ports`); semantics in `docs/contracts/graph-format.md` §4.

use serde_json::{Value, json};

fn flow(
    id: &str,
    description: &str,
    entry: &str,
    props: &[&str],
    inputs: Value,
    outputs: Value,
) -> Value {
    json!({
        "id": id, "version": "1.0", "title": id, "category": "utils/flow", "description": description,
        "inputs": inputs, "outputs": outputs,
        "implementations": [{"worker": "rust", "entry": entry}],
        "ports_from": {"subgraph": {"props": props}},
    })
}

pub(super) fn nodes() -> Vec<Value> {
    vec![
        flow(
            "Map",
            "Runs the body once per element of the `over` inputs (lists zip; a one-element list broadcasts).",
            "flow.map",
            &["body"],
            json!([{
                "name": "continue_on_error", "ty": "Bool", "default": false,
                "description": "A failed element is logged and left out of the result lists; the other elements finish. Off: the first failure fails the Map.",
            }]),
            json!([]),
        ),
        flow(
            "Loop",
            "Runs the body `count` times in sequence; state_* outputs feed the next iteration, collect_* outputs are gathered into lists.",
            "flow.loop",
            &["body"],
            json!([{"name": "count", "ty": "Int", "default": 1, "constraints": {"min": 0}}]),
            json!([]),
        ),
        flow(
            "If",
            "Evaluates only the chosen body (`then` or `else`) and what only it reads.",
            "flow.if",
            &["then", "else"],
            json!([{"name": "cond", "ty": "Bool"}]),
            json!([]),
        ),
        flow(
            "Retry",
            "Runs the body with seed + attempt until it accepts; effect nodes run only for the accepted attempt.",
            "flow.retry",
            &["body"],
            json!([
                {"name": "max_attempts", "ty": "Int", "default": 3, "constraints": {"min": 1, "max": 100}},
                {"name": "seed", "ty": "Seed", "default": {"mode": "random", "value": 0}, "widget": {"seed": {}}},
            ]),
            json!([{"name": "attempts", "ty": "Int"}]),
        ),
    ]
}
