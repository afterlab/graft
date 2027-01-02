//! What goes into a region and comes out of it when it is no node's own work: a list that is known before the run, an output
//! the compiler worked out, a parameter that is handed on. A node that reads it shows what it was given.

use crate::holding::tests::{Bench, graph, own, plugin, t};
use crate::{Holding, JobSnapshot};
use graft_protocol::ValueRepr;
use serde_json::{Value, json};

fn bench(name: &str) -> Bench {
    let float = json!({"id": "Look", "version": "1.0", "title": "Look", "category": "t", "output_node": true,
        "writes": "session", "inputs": [{"name": "after", "ty": "Float"}], "outputs": [{"name": "out", "ty": "Int"}],
        "implementations": [{"worker": "python", "entry": "t:run"}]});
    let float = plugin("acme.float", vec![float]);
    Bench::new(name, vec![own(), graft_std::std_manifest(), float])
}

fn value(v: Value) -> Value {
    json!({ "value": v })
}

fn list(items: &[Value]) -> Value {
    let items = items.iter().enumerate();
    let items: serde_json::Map<String, Value> = items
        .map(|(i, v)| (format!("items.{i}"), v.clone()))
        .collect();
    json!({"type": "graft.std@1.0/MakeList", "inputs": items})
}

/// a + 0, worked out by the compiler when `a` is known.
fn sum(a: Value) -> Value {
    json!({"type": "graft.std@1.0/Math", "inputs": {"a": a}})
}

fn region(kind: &str, props: Value, inputs: Value) -> Value {
    json!({"type": format!("graft.flow@1.0/{kind}"), "props": props, "inputs": inputs})
}

async fn run(bench: &Bench, doc: &Value) -> JobSnapshot {
    bench.run(doc, Holding::default()).await
}

/// The nodes the worker ran with what each was given as `after`, in order of their paths.
fn given(bench: &Bench) -> Vec<(String, Value)> {
    let ran = std::mem::take(&mut *crate::lock(&bench.ran));
    let mut all: Vec<(String, Value)> = ran
        .into_iter()
        .map(|e| {
            let after = e.inputs.iter().find(|(p, _)| p.as_str() == "after");
            let after = after.map_or(Value::Null, |(_, v)| match &v.repr {
                ValueRepr::Inline { value } => value.clone(),
                other => json!(format!("{other:?}")),
            });
            (e.node_path, after)
        })
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0));
    all
}

/// Each item of a list that is known before the run gets its round, beside a list the run makes too.
#[tokio::test(flavor = "multi_thread")]
async fn a_node_runs_for_each_item_of_a_constant_list() {
    let two = json!({"id": "Two", "version": "1.0", "title": "Two", "category": "t", "outputs": [{"name": "out", "ty": "Int"}],
        "inputs": [{"name": "after", "ty": "Int"}, {"name": "more", "ty": "Int"}],
        "implementations": [{"worker": "python", "entry": "t:run"}]});
    let two = plugin("acme.two", vec![two]);
    let bench = Bench::new("constant-list", vec![own(), graft_std::std_manifest(), two]);
    let nodes = json!({
        "known": list(&[value(json!(3)), value(json!(5))]), "work": t("Work", "known:list"), "show": t("Show", "work:out"),
        "one": t("Work", ""), "made": list(&[json!({"from": "one:out"}), value(json!(7))]),
        "two": {"type": "acme.two@1.0/Two", "inputs": {"after": {"from": "known:list"}, "more": {"from": "made:list"}}},
        "show_two": t("Show", "two:out"),
        // A node the compiler can work out, for each item.
        "twos": list(&[value(json!(11.5)), value(json!(13.5))]), "sums": sum(json!({"from": "twos:list"})), "after": t("Work", "sums:int"),
        "show_after": t("Show", "after:out"),
    });
    let end = run(&bench, &graph(nodes, json!({}))).await;
    let all = given(&bench);
    let of = |name: &str| -> Vec<Value> {
        let of = all
            .iter()
            .filter(|(p, _)| p.contains(name) && !p.contains("show"));
        let mut of: Vec<Value> = of.map(|(_, v)| v.clone()).collect();
        // The rounds go at the same time.
        of.sort_by_key(Value::as_i64);
        of
    };
    assert_eq!(of("work"), [json!(3), json!(5)], "{all:?}");
    assert_eq!(of("two"), [json!(3), json!(5)], "{all:?}");
    assert_eq!(of("after"), [json!(11), json!(13)], "{all:?}");
    assert!(
        end.nodes.keys().any(|n| n.starts_with("work")),
        "{:?}",
        end.nodes
    );
}

/// An output of a body that no node makes in the run comes out all the same: what the compiler worked out, what a bypassed
/// node or a subgraph hands on, and a parameter.
#[tokio::test(flavor = "multi_thread")]
async fn a_body_gives_what_is_known_before_it_runs() {
    let bench = bench("given");
    let body = |start: i64, name: &dyn Fn(&str) -> String, inputs: Value, more: Value| {
        let out =
            |n: &str, ty: &str, from: &str| json!({"name": name(n), "type": ty, "from": from});
        let mut outputs = vec![
            out("worked", "Int", "sum:int"),
            out("float", "Float", "sum:float"),
            out("handed", "Int", "$in:x"),
            out("called", "Int", "call:out"),
            out("passed", "Int", "off:out"),
            out("made", "Int", "work:out"),
        ];
        outputs.extend(more.as_array().unwrap().iter().cloned());
        let mut off = t("Work", "sum:int");
        off["mode"] = "bypass".into();
        json!({"title": "Body", "inputs": inputs, "outputs": outputs, "nodes": {
            "sum": sum(value(json!(start))), "work": {"type": "acme.t@1.0/Work", "inputs": {"after": value(json!(start + 1))}},
            "call": {"type": "@sub/hands_on", "inputs": {"v": value(json!(start + 2))}}, "off": off,
            "yes": {"type": "graft.std@1.0/Compare", "inputs": {"op": value(json!("eq")), "a": value(json!(1)), "b": value(json!(1))}},
        }})
    };
    let plain = |n: &str| n.to_owned();
    let collect = |n: &str| format!("collect_{n}");
    let x = json!({"name": "x", "type": "Int"});
    let subgraphs = json!({
        "hands_on": {"title": "Hands on", "inputs": [{"name": "v", "type": "Int"}], "outputs": [{"name": "out", "type": "Int", "from": "$in:v"}], "nodes": {}},
        "map": body(100, &plain, json!([x]), json!([])),
        "loop": body(200, &collect, json!([x, {"name": "state_a", "type": "Int"}, {"name": "state_b", "type": "Int"}]),
            json!([{"name": "state_a", "type": "Int", "from": "$in:state_b"}, {"name": "state_b", "type": "Int", "from": "$in:state_a"}])),
        "then": body(300, &plain, json!([x]), json!([])),
        "else": body(400, &plain, json!([x]), json!([])),
        "retry": body(500, &plain, json!([x, {"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}]),
            json!([{"name": "accept", "type": "Bool", "from": "yes:result"}])),
    });
    let branches = json!({"then": "then", "else": "else"});
    let mut nodes = json!({
        "map": region("Map", json!({"body": "map", "over": ["x"]}), json!({"x": {"from": "list:list"}})),
        "list": list(&[value(json!(1001)), value(json!(1002))]),
        "loop": region("Loop", json!({"body": "loop"}),
            json!({"count": value(json!(3)), "x": value(json!(2001)), "state_a": value(json!(2011)), "state_b": value(json!(2012))})),
        "if": region("If", branches.clone(), json!({"cond": value(json!(true)), "x": value(json!(3001))})),
        "no": t("Yes", ""),
        "if_run": region("If", branches, json!({"cond": {"from": "no:out"}, "x": value(json!(3002))})),
        "retry": region("Retry", json!({"body": "retry"}),
            json!({"x": value(json!(5001)), "max_attempts": value(json!(1)), "seed": value(json!({"mode": "fixed", "value": 1}))})),
    });
    // Each output goes to a node of its own; the lists of Map and Loop give it a round for each item.
    let outs = ["worked", "float", "handed", "called", "passed", "made"];
    for region in ["map", "loop", "if", "if_run", "retry"] {
        let mut of: Vec<String> = match region {
            "loop" => outs.iter().map(|o| format!("collect_{o}")).collect(),
            _ => outs.iter().map(|o| (*o).to_owned()).collect(),
        };
        if region == "loop" {
            of.extend(["state_a".to_owned(), "state_b".to_owned()]);
        }
        for o in of {
            let from = format!("{region}:{o}");
            let show = match o.ends_with("float") {
                true => {
                    json!({"type": "acme.float@1.0/Look", "inputs": {"after": {"from": from}}})
                }
                false => t("Show", &from),
            };
            nodes[format!("show_{region}_{o}")] = show;
        }
    }
    run(&bench, &graph(nodes, subgraphs)).await;
    let all = given(&bench);
    let of = |name: &str| -> Vec<i64> {
        let starts = |p: &str| {
            p.strip_prefix(name)
                .is_some_and(|r| r.is_empty() || r.starts_with('['))
        };
        let mut of: Vec<i64> = (all.iter().filter(|(p, _)| starts(p)))
            .map(|(_, v)| v.as_f64().unwrap() as i64)
            .collect();
        of.dedup();
        of
    };
    let mut wrong = Vec::new();
    let mut see = |name: String, want: Vec<i64>| {
        let got = of(&format!("show_{name}"));
        if got != want {
            wrong.push(format!("{name}: {got:?}, not {want:?}"));
        }
    };
    for (region, start, handed) in [
        ("map", 100, vec![1001, 1002]),
        ("if", 300, vec![3001]),
        ("if_run", 300, vec![3002]),
        ("retry", 500, vec![5001]),
    ] {
        see(format!("{region}_worked"), vec![start]);
        see(format!("{region}_float"), vec![start]);
        see(format!("{region}_handed"), handed);
        see(format!("{region}_called"), vec![start + 2]);
        see(format!("{region}_passed"), vec![start]);
        see(format!("{region}_made"), vec![1]);
    }
    for (o, want) in [
        ("worked", 200),
        ("float", 200),
        ("handed", 2001),
        ("called", 202),
        ("passed", 200),
        ("made", 1),
    ] {
        see(format!("loop_collect_{o}"), vec![want]);
    }
    // They change places in each of three rounds.
    see("loop_state_a".into(), vec![2012]);
    see("loop_state_b".into(), vec![2011]);
    assert!(wrong.is_empty(), "{wrong:#?}");
}
