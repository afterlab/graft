//! What a part of a workflow holds, where values come from, and what changed since a revision, with the shipped nodes.

use super::*;
use crate::{Config, DocSource, EngineApi};
use graft_graph::{Find, InputValue, SelectOp, ValueFrom};
use serde_json::{Value, json};

pub(super) struct Desk {
    pub engine: Arc<LocalEngine>,
    pub dir: PathBuf,
    pub doc: DocId,
}

impl Drop for Desk {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(super) fn me() -> Origin {
    Origin::Mcp {
        client: "helper".into(),
    }
}

impl Desk {
    pub fn open(name: &str, nodes: Value, subgraphs: Value) -> Self {
        let graph = json!({"format": "graft.graph", "version": 1, "id": name, "nodes": nodes, "subgraphs": subgraphs});
        Self::with(name, GraphDoc::load(&graph.to_string()).unwrap())
    }

    pub fn with(name: &str, graph: GraphDoc) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-read-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, true).unwrap();
        let doc = engine.open(DocSource::Json { graph }).unwrap();
        Self { engine, dir, doc }
    }

    pub fn wait<T>(&self, f: impl Future<Output = T>) -> T {
        self.engine.handle().block_on(f)
    }

    pub fn graph(&self) -> GraphDoc {
        self.engine.graph_of(&self.doc).unwrap().1
    }

    pub fn revision(&self) -> Revision {
        self.engine.graph_revision(&self.doc)
    }

    pub fn by(&self, origin: Origin, ops: Value) -> Applied {
        let tx = transaction(ops);
        self.wait(self.engine.edit_graph(self.doc.clone(), tx, None, origin))
            .unwrap()
    }

    pub fn part(&self, query: Value) -> GraphPart {
        let query: GraphQuery = serde_json::from_value(query).unwrap();
        self.wait(self.engine.read_graph(self.doc.clone(), query))
            .unwrap()
    }

    /// The nodes of a part: `n_a`, and `sg_x/n_a` in a subgraph.
    fn names(&self, query: Value) -> Vec<String> {
        names(&self.part(query).graph)
    }

    fn since(&self, revision: Revision) -> ChangesSince {
        self.wait(self.engine.changes_since(self.doc.clone(), revision))
            .unwrap()
    }
}

pub(super) fn transaction(ops: Value) -> Transaction {
    Transaction {
        ops: serde_json::from_value(ops).unwrap(),
        label: None,
        coalesce: None,
    }
}

fn names(graph: &GraphDoc) -> Vec<String> {
    let mut out = Vec::new();
    for scope in graph.scopes() {
        for id in graph.scope_nodes(&scope).unwrap().keys() {
            out.push(match &scope {
                Scope::Root => id.to_string(),
                inner => format!("{inner}/{id}"),
            });
        }
    }
    out.sort();
    out
}

fn sorted(all: &[&str]) -> Vec<String> {
    let mut all: Vec<String> = all.iter().map(ToString::to_string).collect();
    all.sort();
    all
}

pub(super) fn text(value: &str) -> Value {
    json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": value}}})
}

pub(super) fn join(parts: &[&str]) -> Value {
    let parts = parts.iter().enumerate();
    let parts: serde_json::Map<String, Value> = parts
        .map(|(i, from)| (format!("parts.{i}"), json!({"from": from})))
        .collect();
    json!({"type": "graft.std@1.0/StringConcat", "inputs": parts})
}

pub(super) fn see(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": from}}})
}

fn call(id: &str, inputs: Value) -> Value {
    json!({"type": format!("@sub/{id}"), "inputs": inputs})
}

/// A subgraph of two lanes, a to x and b to y, in another one that is called by the top graph; and called by it directly.
fn nested() -> (Value, Value) {
    let port = |name: &str| json!({"name": name, "type": "String"});
    let given = |name: &str, from: &str| json!({"name": name, "type": "String", "from": from});
    let inner = json!({"title": "Lanes", "inputs": [port("a"), {"name": "b", "type": "String", "default": "bee"}],
        "nodes": {"n_ca": join(&["$in:a"]), "n_cb": join(&["$in:b"])},
        "outputs": [given("x", "n_ca:text"), given("y", "n_cb:text")]});
    let outer = json!({"title": "Outer", "inputs": [port("p"), port("q")],
        "nodes": {"n_in": call("sg_in", json!({"a": {"from": "$in:p"}, "b": {"from": "$in:q"}}))},
        "outputs": [given("x", "n_in:x"), given("y", "n_in:y")]});
    let nodes = json!({
        "n_one": text("one"), "n_two": text("two"), "n_three": text("three"),
        "n_out": call("sg_out", json!({"p": {"from": "n_one:value"}, "q": {"from": "n_two:value"}})),
        "n_x": see("n_out:x"), "n_y": see("n_out:y"),
        "n_direct": call("sg_in", json!({"a": {"from": "n_three:value"}})), "n_z": see("n_direct:x"),
    });
    (nodes, json!({"sg_in": inner, "sg_out": outer}))
}

#[test]
fn a_walk_goes_through_nested_subgraphs_by_their_sockets() {
    let (nodes, subs) = nested();
    let d = Desk::open("nested", nodes, subs);
    let lane_a = ["n_one", "n_out", "n_x", "sg_out/n_in", "sg_in/n_ca"];
    assert_eq!(
        d.names(json!({"upstream": "n_x"})),
        sorted(&lane_a),
        "not the other lane"
    );
    assert_eq!(d.names(json!({"upstream": "n_x:value"})), sorted(&lane_a));
    assert_eq!(d.names(json!({"downstream": "n_one"})), sorted(&lane_a));
    assert_eq!(
        d.names(json!({"downstream": "n_one:value"})),
        sorted(&lane_a)
    );
    assert_eq!(
        d.names(json!({"upstream": "n_out:q"})),
        sorted(&["n_out", "n_two"]),
        "of an input only what feeds it"
    );
    // From inside it goes out to every node that runs the subgraph.
    let up = [
        "sg_in/n_ca",
        "sg_out/n_in",
        "n_out",
        "n_one",
        "n_direct",
        "n_three",
    ];
    assert_eq!(
        d.names(json!({"upstream": "n_ca", "scope": "sg_in"})),
        sorted(&up)
    );
    assert_eq!(
        d.names(json!({"upstream": "n_ca"})),
        sorted(&up),
        "only one scope has it"
    );
    let down = [
        "sg_in/n_ca",
        "sg_out/n_in",
        "n_out",
        "n_x",
        "n_direct",
        "n_z",
    ];
    assert_eq!(
        d.names(json!({"downstream": "$in:a", "scope": "sg_in"})),
        sorted(&down)
    );
    assert_eq!(
        d.names(json!({"upstream": "$out:x", "scope": "sg_in"})),
        sorted(&up)
    );
    // A depth keeps it in.
    assert_eq!(
        d.names(json!({"upstream": "$out:x", "scope": "sg_in", "depth": 0})),
        ["sg_in/n_ca"]
    );
    for (asked, says) in [
        (json!({"upstream": "n_gone"}), "no node n_gone"),
        (json!({"upstream": "n_x:nope"}), "n_x has no port nope"),
        (
            json!({"scope": "sg_no"}),
            "this workflow has root, sg_in, sg_out",
        ),
        (json!({"nodes": ["n_x", "n_no"]}), "no node n_no"),
    ] {
        let query: GraphQuery = serde_json::from_value(asked).unwrap();
        let no = d
            .wait(d.engine.read_graph(d.doc.clone(), query))
            .unwrap_err();
        assert!(no.to_string().contains(says), "{no}");
    }
}

#[test]
fn a_walk_goes_through_switches_names_and_nodes_that_are_off() {
    let mut off = join(&["n_a:value"]);
    off["mode"] = "muted".into();
    let mut past = join(&["n_b:value"]);
    past["mode"] = "bypass".into();
    let nodes = json!({
        "n_a": text("a"), "n_b": text("b"), "n_c": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "WORD"}}}, "n_alone": text("alone"),
        "n_off": off, "n_past": past,
        "n_sw": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"value": 0}, "values.0": {"from": "n_past:text"}, "values.1": {"from": "n_c:value"}}},
        "n_set": {"type": "graft.std@1.0/Set", "inputs": {"name": {"value": "picked"}, "value": {"from": "n_sw:value"}}},
        "n_get": {"type": "graft.std@1.0/Get", "inputs": {"name": {"value": "picked"}}},
        "n_see": see("n_get:value"), "n_dim": see("n_off:text"),
    });
    let mut graph = json!({"format": "graft.graph", "version": 1, "id": "switch", "nodes": nodes});
    // The link into the Set takes a way of its own.
    graph["layout"] =
        json!({"root": {"reroutes": {"r_1": [5.0, 5.0]}, "routes": {"n_set:value": ["r_1"]}}});
    let d = Desk::with("switch", GraphDoc::load(&graph.to_string()).unwrap());
    let all = ["n_see", "n_get", "n_set", "n_sw", "n_past", "n_b", "n_c"];
    assert_eq!(d.names(json!({"upstream": "n_see"})), sorted(&all));
    let down = ["n_see", "n_get", "n_set", "n_sw", "n_past", "n_b"];
    assert_eq!(d.names(json!({"downstream": "n_b"})), sorted(&down));
    assert_eq!(
        d.names(json!({"upstream": "n_dim"})),
        sorted(&["n_dim", "n_off", "n_a"])
    );
    // What a run takes: not the branch the switch leaves, and nothing behind a muted node.
    let active = d.names(json!({"upstream": "n_see", "active": true}));
    assert!(
        !active.contains(&"n_c".into()) && active.contains(&"n_b".into()),
        "{active:?}"
    );
    assert_eq!(
        active,
        sorted(&["n_see", "n_get", "n_set", "n_sw", "n_past", "n_b"])
    );
    assert_eq!(
        d.names(json!({"upstream": "n_dim", "active": true})),
        [""; 0]
    );
    assert_eq!(d.names(json!({"find": "off"})), ["n_off", "n_past"]);
    assert_eq!(d.names(json!({"find": "unconnected"})), ["n_alone"]);
    assert_eq!(d.names(json!({"find": "outputs"})), ["n_dim", "n_see"]);
    assert_eq!(
        d.names(json!({"types": ["string", "graft.std/Switch"]})),
        sorted(&["n_a", "n_b", "n_alone", "n_sw"])
    );
}

/// The next round of a loop reads what the last one made.
#[test]
fn a_walk_goes_round_a_loop() {
    let port = |name: &str| json!({"name": name, "type": "String"});
    let body = json!({"title": "Body", "inputs": [port("state_a"), port("state_b"), port("idle")],
        "nodes": {"n_a": join(&["$in:state_b"]), "n_b": join(&["$in:state_b"]), "n_idle": join(&["$in:idle"])},
        "outputs": [{"name": "state_a", "type": "String", "from": "n_a:text"}, {"name": "state_b", "type": "String", "from": "n_b:text"},
            {"name": "collect_idle", "type": "String", "from": "n_idle:text"}]});
    let inputs = json!({"count": {"from": "n_count:value"}, "state_a": {"from": "n_s1:value"}, "state_b": {"from": "n_s2:value"}, "idle": {"from": "n_s3:value"}});
    let nodes = json!({
        "n_count": {"type": "graft.std@1.0/Int", "inputs": {"value": {"value": 2}}}, "n_s1": text("1"), "n_s2": text("2"), "n_s3": text("3"),
        "n_loop": {"type": "graft.flow@1.0/Loop", "inputs": inputs, "props": {"body": "sg_body"}},
        "n_see": see("n_loop:state_a"),
    });
    let d = Desk::open("loop", nodes, json!({"sg_body": body}));
    assert_eq!(
        d.names(json!({"upstream": "n_see"})),
        sorted(&[
            "n_see",
            "n_loop",
            "n_count",
            "n_s2",
            "sg_body/n_a",
            "sg_body/n_b"
        ])
    );
    assert_eq!(
        d.names(json!({"downstream": "n_s2"})),
        sorted(&["n_s2", "n_loop", "n_see", "sg_body/n_a", "sg_body/n_b"])
    );
    assert_eq!(
        d.names(json!({"upstream": "n_b", "scope": "sg_body"})),
        sorted(&["sg_body/n_b", "n_loop", "n_s2"])
    );
}

#[test]
fn a_part_says_what_it_leaves_out() {
    let (nodes, subs) = nested();
    let d = Desk::open("parts", nodes, subs);
    let root = d.part(json!({"scope": "root", "depth": 0}));
    assert!(root.graph.subgraphs.is_empty() && root.scopes.is_empty() && root.cut.is_empty());
    assert_eq!(names(&root.graph).len(), 8);
    assert_eq!(d.names(json!({"depth": 1})).len(), 8 + 1 + 2);
    assert_eq!(
        d.names(json!({"scope": "sg_out", "depth": 0})),
        ["sg_out/n_in"]
    );
    let inner = d.part(json!({"scope": "sg_out"}));
    assert_eq!(
        names(&inner.graph),
        ["sg_in/n_ca", "sg_in/n_cb", "sg_out/n_in"]
    );
    let of = |p: &GraphPart, scope: &str| {
        let place = p
            .scopes
            .iter()
            .find(|s| s.scope.to_string() == scope)
            .unwrap();
        let calls = place
            .called_by
            .iter()
            .map(|c| format!("{}/{}", c.scope, c.node));
        calls.collect::<Vec<_>>()
    };
    assert_eq!(of(&inner, "sg_in"), ["root/n_direct", "sg_out/n_in"]);
    assert_eq!(of(&inner, "sg_out"), ["root/n_out"]);
    let one = d.part(json!({"nodes": ["n_out"]}));
    let cut: Vec<String> = one
        .cut
        .iter()
        .map(|c| format!("{} {}", c.from, c.to))
        .collect();
    assert_eq!(
        cut,
        [
            "n_one:value n_out:p",
            "n_two:value n_out:q",
            "n_out:x n_x:value",
            "n_out:y n_y:value"
        ]
    );
    let inside = d.part(json!({"nodes": ["n_ca"]}));
    assert!(
        inside.cut.len() == 1 && inside.cut[0].to.to_string() == "$out:y",
        "{:?}",
        inside.cut
    );
    // All of it is the document.
    assert_eq!(
        names(&d.part(json!({"values": true})).graph),
        names(&d.graph())
    );
}

#[test]
fn every_question_finds_its_nodes() {
    let fox = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/input/fox.jpg");
    let load =
        json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": fox}}}});
    let inner = json!({"title": "Save", "inputs": [{"name": "image", "type": "Image"}], "outputs": [],
        "nodes": {"n_save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": "$in:image"}}}}});
    let unused = json!({"title": "Nobody", "inputs": [], "outputs": [], "nodes": {"n_show": see("n_t:value"), "n_t": text("t")}});
    let nodes = json!({
        "n_load": load, "n_empty": {"type": "graft.core@1.0/LoadImage", "inputs": {}},
        "n_vae": {"type": "graft.core@1.0/LoadVAE", "inputs": {"vae": {"value": {"kind": "vae", "name": "gone.safetensors", "arch": "sdxl"}}}},
        "n_call": call("sg_save", json!({"image": {"from": "n_load:image"}})),
        "n_ask": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"from": "n_url:value"}}}, "n_url": text("http://127.0.0.1:9"),
    });
    let d = Desk::open("find", nodes, json!({"sg_save": inner, "sg_no": unused}));
    let find = |find: Find| d.names(json!({"find": find}));
    assert_eq!(find(Find::Models), ["n_vae"]);
    assert_eq!(find(Find::Files), ["n_load"]);
    assert_eq!(
        find(Find::Outputs),
        ["n_ask", "sg_no/n_show", "sg_save/n_save"]
    );
    assert_eq!(find(Find::Effects), ["n_ask"]);
    assert_eq!(
        find(Find::Unconnected),
        sorted(&["n_empty", "n_vae", "sg_no/n_show", "sg_no/n_t"]),
        "what saves in a subgraph is reached through its call; a subgraph nobody calls does nothing"
    );
    assert_eq!(find(Find::Off), [""; 0]);
    assert_eq!(
        d.names(json!({"find": "outputs", "active": true})),
        ["n_ask", "sg_save/n_save"]
    );
}

#[test]
fn a_value_says_where_it_comes_from_in_each_call() {
    let (mut nodes, subs) = nested();
    nodes["n_own"] = call(
        "sg_in",
        json!({"a": {"value": "mine"}, "b": {"value": "own"}}),
    );
    nodes["n_chain"] =
        json!({"type": "graft.std@1.0/StringReplace", "inputs": {"text": {"from": "n_direct:y"}}});
    let d = Desk::open("values", nodes, subs);
    let about = d
        .wait(
            d.engine
                .describe_subgraph(d.doc.clone(), "@sub/sg_in".into()),
        )
        .unwrap();
    assert_eq!(
        (about.r#type.as_str(), about.title.as_str()),
        ("@sub/sg_in", "Lanes")
    );
    assert_eq!(about.inputs[0].inner, ["n_ca:parts.0"]);
    assert_eq!(about.outputs[1].inner, ["n_cb:text"]);
    assert_eq!(about.inputs[1].default, Some(json!("bee")));
    let value = |call: &str, port: &str| -> InputValue {
        let call = about
            .calls
            .iter()
            .find(|c| c.node.as_str() == call)
            .unwrap();
        call.inputs[&graft_types::PortName::new(port)].clone()
    };
    assert_eq!(
        (value("n_own", "b").is, value("n_own", "b").value),
        (ValueFrom::Own, Some(json!("own")))
    );
    assert_eq!(
        (value("n_direct", "b").is, value("n_direct", "b").value),
        (ValueFrom::Default, Some(json!("bee")))
    );
    let linked = value("n_direct", "a");
    assert_eq!(linked.is, ValueFrom::Link);
    assert_eq!(
        (linked.from.unwrap().to_string(), linked.value),
        ("n_three:value".into(), Some(json!("three")))
    );
    let through = value("n_in", "b");
    assert_eq!(
        (through.is, through.value),
        (ValueFrom::Link, Some(json!("two"))),
        "through the outer call"
    );
    let outer = d
        .wait(d.engine.describe_subgraph(d.doc.clone(), "sg_out".into()))
        .unwrap();
    assert_eq!(outer.inside, [SubgraphId::new("sg_in")]);
    let no = d
        .wait(d.engine.describe_subgraph(d.doc.clone(), "sg_no".into()))
        .unwrap_err();
    assert_eq!(no.to_string(), "unknown node type @sub/sg_no");

    let values = |query: Value| serde_json::to_value(d.part(query).values).unwrap();
    let all = values(json!({"nodes": ["n_chain", "n_cb"], "values": true}));
    // Inside, three calls give three values: none is said.
    assert_eq!(
        all["sg_in"]["n_cb"]["parts.0"],
        json!({"is": "link", "from": "$in:b"})
    );
    assert_eq!(all["root"]["n_chain"]["text"]["is"], "link");
    let chain = all["root"]["n_chain"].as_object().unwrap();
    assert!(chain.values().any(|v| v["is"] == "default"));
    assert!(d.part(json!({"nodes": ["n_chain"]})).values.is_empty());
}

#[test]
fn what_changed_since_a_revision() {
    let nodes = json!({"n_a": text("a"), "n_b": text("b"), "n_j": join(&["n_a:value"]), "n_see": see("n_j:text")});
    let d = Desk::open("since", nodes, json!({}));
    let same = d.since(0);
    assert!(same.changes.is_empty() && !same.too_old && same.revision == 0);
    d.by(
        me(),
        json!([{"op": "set_input", "scope": "root", "to": "n_a:value", "value": "x"}]),
    );
    d.by(Origin::Ui, json!([
        {"op": "add_node", "scope": "root", "id": "n_new", "type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "n_b:value"}}},
        {"op": "connect", "scope": "root", "from": "n_new:text", "to": "n_see:value"}]));
    d.by(
        me(),
        json!([{"op": "set_node_mode", "scope": "root", "ids": ["n_b"], "mode": "muted"}]),
    );
    d.by(
        me(),
        json!([{"op": "remove_nodes", "scope": "root", "ids": ["n_j"]}]),
    );
    let item = serde_json::from_value::<SelectOp>(
        json!({"op": "set", "items": [{"kind": "node", "id": ["root", "n_see"]}]}),
    )
    .unwrap();
    d.engine.select(&d.doc, item).unwrap();
    let s = d.since(0);
    let places =
        |all: &[graft_graph::NodePlace]| all.iter().map(|n| n.node.to_string()).collect::<Vec<_>>();
    assert_eq!(
        (
            places(&s.changes.nodes_added),
            places(&s.changes.nodes_removed)
        ),
        (vec!["n_new".into()], vec!["n_j".into()])
    );
    let inputs = s.changes.inputs_changed.iter().map(|i| i.to.to_string());
    assert_eq!(
        inputs.collect::<Vec<_>>(),
        ["n_a:value", "n_new:parts.0", "n_see:value"]
    );
    let field = &s.changes.nodes_changed[0];
    assert_eq!(
        (field.field.as_str(), &field.before, &field.after),
        ("mode", &json!("active"), &json!("muted"))
    );
    assert_eq!(s.selection.items.len(), 1);
    assert_eq!(s.revision, 4);

    // One step back and forth again: nothing changed, though the revision did.
    let now = d.revision();
    d.engine.step_history(&d.doc, false, None).unwrap();
    assert_eq!(places(&d.since(now).changes.nodes_added), ["n_j"]);
    d.engine.step_history(&d.doc, true, None).unwrap();
    assert!(d.since(now).changes.is_empty() && d.revision() == now + 2);
    assert_eq!(d.since(0).changes, s.changes);
    assert!(
        d.since(now + 50).too_old,
        "a revision this document never had"
    );

    // Where a slider began is as far as the middle of its way goes.
    let drag = |value: &str| {
        let mut tx = transaction(
            json!([{"op": "set_input", "scope": "root", "to": "n_a:value", "value": value}]),
        );
        tx.coalesce = Some(graft_graph::CoalesceKey("drag".into()));
        d.engine
            .edit(&d.doc, tx, None, Origin::Ui)
            .unwrap()
            .revision
    };
    let (first, _) = (drag("1"), drag("2"));
    let way = d.since(first).changes.inputs_changed;
    assert_eq!(
        serde_json::to_value(&way[0]).unwrap()["before"],
        json!({"value": "x"})
    );
    for n in 0..600 {
        d.by(Origin::Ui, json!([{"op": "set_node_title", "scope": "root", "id": "n_a", "title": format!("{n}")}]));
    }
    assert!(d.since(0).too_old && d.since(first).too_old);
    let near = d.since(d.revision() - 500);
    assert!(
        !near.too_old && near.changes.nodes_changed.len() == 1,
        "{near:?}"
    );
}

/// Who read a workflow before it was closed is told so, and not what changed since another state with the same number.
#[test]
fn what_was_read_before_a_workflow_was_opened_again_is_too_old() {
    let mut d = Desk::open(
        "again",
        json!({"n_a": text("a"), "n_b": text("b")}),
        json!({}),
    );
    let title = |n: usize| json!([{"op": "set_node_title", "scope": "root", "id": "n_a", "title": format!("{n}")}]);
    d.by(me(), title(1));
    d.by(me(), title(2));
    let (read, graph) = (d.revision(), d.graph());
    d.engine.close_document(&d.doc).unwrap();
    d.doc = d.engine.open(DocSource::Json { graph }).unwrap();
    let opened = d.revision();
    for n in 3..8 {
        d.by(me(), title(n));
        for old in [0, read] {
            let since = d.since(old);
            assert!(since.too_old && since.changes.is_empty(), "{since:?}");
        }
    }
    let since = d.since(opened);
    assert!(!since.too_old && since.changes.nodes_changed.len() == 1);
}

/// A problem has one id in the check, in an edit's numbers and in what changed since.
#[test]
fn an_edit_is_told_in_numbers() {
    let file = |path: &str| json!({"path": path});
    let load = |path: &str| json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": file(path)}}});
    let fox = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/input/fox.jpg");
    let nodes = json!({"n_a": load("gone.png"), "n_b": load("lost.png"), "n_sa": see("n_a:image"), "n_sb": see("n_b:image")});
    let d = Desk::open("numbers", nodes, json!({}));
    let mended = d.by(
        me(),
        json!([{"op": "set_input", "scope": "root", "to": "n_a:file", "value": file(fox)}]),
    );
    let s = mended.summary.unwrap();
    assert_eq!((s.nodes_modified, s.links_changed), (1, 0));
    assert_eq!(
        (
            s.problems_resolved,
            s.problems_introduced,
            s.problems_remaining
        ),
        (1, 0, 1)
    );
    assert!(mended.edit.unwrap().starts_with("e_"));
    let broke = d.by(
        me(),
        json!([
        {"op": "set_input", "scope": "root", "to": "n_a:file", "value": file("other.png")},
        {"op": "connect", "scope": "root", "from": "n_a:image", "to": "n_sb:value"}]),
    );
    let s = broke.summary.unwrap();
    assert_eq!(
        (s.nodes_modified, s.links_changed, s.problems_introduced),
        (2, 1, 1)
    );
    let told: Vec<&str> = broke.diagnostics.iter().map(|p| p.code.as_str()).collect();
    assert_eq!(told, ["file.missing"], "the same that is counted");
    let source = crate::GraphSource::Doc { doc: d.doc.clone() };
    let all = d.wait(d.engine.validate(source)).unwrap();
    let id = broke.diagnostics[0].id.as_ref().unwrap();
    assert!(all.0.iter().any(|p| p.id.as_ref() == Some(id)));
    assert_eq!(d.since(1).problems_new[0].id.as_ref(), Some(id));
    assert_eq!(d.since(0).problems_gone.len(), 1, "gone.png");
    // The app's own edits are not checked for it.
    assert!(
        d.by(
            Origin::Ui,
            json!([{"op": "set_node_title", "scope": "root", "id": "n_a", "title": "x"}])
        )
        .summary
        .is_none()
    );
}
