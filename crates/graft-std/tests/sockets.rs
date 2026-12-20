//! The sockets of a subgraph, changed the way the app does it (`socket_edit`): every node that runs the
//! subgraph follows with its wires and values, names stay unique, flow nodes keep what they need, and one
//! undo brings everything back.

use graft_graph::options::{Becomes, ChoiceOption, TextControl, socket_control};
use graft_graph::sockets::{SocketEdit, socket_edit, socket_loss};
use graft_graph::*;
use graft_registry::NodeRegistry;
use graft_std::{flow_manifest, std_manifest};
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct NoModels;
impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

fn open(doc: Value) -> Session {
    let registry = NodeRegistry::load(vec![std_manifest(), flow_manifest()], &[]).unwrap();
    let doc: GraphDoc = serde_json::from_value(doc).unwrap();
    Session::new(doc, Arc::new(registry), Arc::new(NoModels)).0
}

fn string(v: &str) -> Value {
    json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": v}}})
}

/// A subgraph joining `first` and `second`, called at the root, inside another subgraph, and twice there.
fn joined() -> Value {
    let call = |a: &str| json!({"type": "@sub/sg_join", "inputs": {"first": {"from": format!("{a}:value")}, "second": {"value": "typed"}}});
    let read = |c: &str| json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": format!("{c}:text")}}});
    json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_a": string("a"), "n_call": call("n_a"), "n_read": read("n_call"),
            "n_outer": {"type": "@sub/sg_outer", "inputs": {}}},
        "subgraphs": {
            "sg_join": {"title": "Join", "inputs": [
                {"name": "first", "type": "String", "default": ""}, {"name": "second", "type": "String", "default": "", "label": "Second"}],
                "outputs": [{"name": "text", "type": "String", "from": "n_join:text"}],
                "nodes": {"n_join": {"type": "graft.std@1.0/StringConcat", "inputs": {
                    "parts.0": {"from": "$in:first"}, "parts.1": {"from": "$in:second"}, "parts.2": {"from": "$in:first"}}}}},
            "sg_outer": {"title": "Outer", "inputs": [], "outputs": [],
                "nodes": {"n_b": string("b"), "n_in1": call("n_b"), "n_in2": call("n_b")}},
        },
    })
}

fn sg(id: &str) -> SubgraphId {
    SubgraphId::new(id)
}

fn name(n: &str) -> PortName {
    PortName::new(n)
}

fn change(s: &mut Session, id: &str, edit: SocketEdit) -> Result<PortName, String> {
    let plan = socket_edit(&s.snapshot(), &sg(id), edit)?;
    let tx = Transaction {
        ops: plan.ops,
        label: None,
        coalesce: None,
    };
    s.apply(tx, Origin::Ui, None).map_err(|e| e.to_string())?;
    Ok(plan.name)
}

fn input_names(s: &Session, id: &str) -> Vec<String> {
    s.snapshot().subgraphs[&sg(id)]
        .inputs
        .iter()
        .map(|p| p.name.to_string())
        .collect()
}

fn output_names(s: &Session, id: &str) -> Vec<String> {
    s.snapshot().subgraphs[&sg(id)]
        .outputs
        .iter()
        .map(|p| p.name.to_string())
        .collect()
}

fn node_inputs(s: &Session, scope: &Scope, node: &str) -> Value {
    serde_json::to_value(&s.snapshot().node(scope, &NodeId::new(node)).unwrap().inputs).unwrap()
}

/// The three calls of `sg_join`.
fn calls() -> [(Scope, &'static str, &'static str); 3] {
    let outer = Scope::Subgraph(sg("sg_outer"));
    [
        (Scope::Root, "n_call", "n_a"),
        (outer.clone(), "n_in1", "n_b"),
        (outer, "n_in2", "n_b"),
    ]
}

/// One undo gives back exactly what there was, one redo what the edit made.
fn undone_in_one_step(s: &mut Session, before: &GraphDoc) {
    let after = s.snapshot();
    s.undo(Origin::Ui).expect("an undo step");
    assert_eq!(*s.snapshot(), *before);
    s.redo(Origin::Ui).expect("a redo step");
    assert_eq!(s.snapshot(), after);
    s.undo(Origin::Ui).unwrap();
}

fn port_for(s: &Session, scope: &Scope, node: &str, port: &str) -> InterfacePort {
    s.socket_for_input(
        scope,
        &InPortRef {
            node: NodeId::new(node),
            port: name(port),
        },
    )
    .expect("a socket for that input")
}

#[test]
fn a_rename_keeps_every_wire_and_value() {
    let mut s = open(joined());
    let before = s.snapshot();
    let new = change(
        &mut s,
        "sg_join",
        SocketEdit::Rename {
            input: true,
            name: name("first"),
            to: " Opening  words ".into(),
        },
    )
    .unwrap();
    assert_eq!(new.as_str(), "opening_words");
    assert_eq!(
        s.snapshot().subgraphs[&sg("sg_join")].inputs[0]
            .label
            .as_deref(),
        Some("Opening words")
    );
    for (scope, call, source) in calls() {
        let want = json!({"opening_words": {"from": format!("{source}:value")}, "second": {"value": "typed"}});
        assert_eq!(node_inputs(&s, &scope, call), want, "{call}");
    }
    let inside = node_inputs(&s, &Scope::Subgraph(sg("sg_join")), "n_join");
    assert_eq!(inside["parts.0"], json!({"from": "$in:opening_words"}));
    assert_eq!(inside["parts.2"], json!({"from": "$in:opening_words"}));
    undone_in_one_step(&mut s, &before);

    change(
        &mut s,
        "sg_join",
        SocketEdit::Rename {
            input: false,
            name: name("text"),
            to: "Line".into(),
        },
    )
    .unwrap();
    assert_eq!(
        node_inputs(&s, &Scope::Root, "n_read"),
        json!({"value": {"from": "n_call:line"}})
    );
    undone_in_one_step(&mut s, &before);
}

#[test]
fn a_name_that_is_taken_gets_a_number() {
    let mut s = open(joined());
    let new = change(
        &mut s,
        "sg_join",
        SocketEdit::Rename {
            input: true,
            name: name("first"),
            to: "Second".into(),
        },
    )
    .unwrap();
    assert_eq!(new.as_str(), "second_2");
    assert_eq!(
        s.snapshot().subgraphs[&sg("sg_join")].inputs[0]
            .label
            .as_deref(),
        Some("Second 2")
    );
    for (typed, want) in [("9 lives", "p_9_lives"), ("%%%", "socket")] {
        let first = name(&input_names(&s, "sg_join")[0]);
        let new = change(
            &mut s,
            "sg_join",
            SocketEdit::Rename {
                input: true,
                name: first,
                to: typed.into(),
            },
        )
        .unwrap();
        assert_eq!(new.as_str(), want);
    }
    assert!(
        change(
            &mut s,
            "sg_join",
            SocketEdit::Rename {
                input: true,
                name: name("second"),
                to: "  ".into()
            }
        )
        .is_err()
    );
    // The name is taken, what the socket reads is not.
    let other = SubgraphOutput {
        name: name("text"),
        ty: TypeExpr::Concrete(Type::String),
        label: Some("Other words".into()),
        from: None,
        extra: Default::default(),
    };
    assert_eq!(
        change(&mut s, "sg_join", SocketEdit::AddOutput(other))
            .unwrap()
            .as_str(),
        "text_2"
    );
    let label = s.snapshot().subgraphs[&sg("sg_join")]
        .outputs
        .last()
        .unwrap()
        .label
        .clone();
    assert_eq!(label.as_deref(), Some("Other words"));
}

#[test]
fn a_move_changes_the_order_alone() {
    let mut s = open(joined());
    let before = s.snapshot();
    change(
        &mut s,
        "sg_join",
        SocketEdit::Move {
            input: true,
            name: name("second"),
            by: -1,
        },
    )
    .unwrap();
    assert_eq!(input_names(&s, "sg_join"), ["second", "first"]);
    for (scope, call, source) in calls() {
        assert_eq!(
            node_inputs(&s, &scope, call),
            json!({"first": {"from": format!("{source}:value")}, "second": {"value": "typed"}}),
            "{call}"
        );
    }
    undone_in_one_step(&mut s, &before);
}

#[test]
fn a_removal_ends_exactly_the_wires_it_said() {
    let mut s = open(joined());
    let before = s.snapshot();
    let loss = socket_loss(&before, &sg("sg_join"), true, &name("first"));
    assert_eq!(loss.inside, 2);
    assert_eq!(loss.outside.len(), 3);
    assert!(loss.outside.iter().all(|(_, _, wires)| *wires == 1));
    // A typed value is no wire.
    let typed = socket_loss(&before, &sg("sg_join"), true, &name("second"));
    assert_eq!((typed.outside.len(), typed.values.len()), (0, 3));
    let out = socket_loss(&before, &sg("sg_join"), false, &name("text"));
    assert_eq!(out.outside, vec![(Scope::Root, NodeId::new("n_call"), 1)]);

    change(
        &mut s,
        "sg_join",
        SocketEdit::Remove {
            input: true,
            name: name("first"),
        },
    )
    .unwrap();
    for (scope, call, _) in calls() {
        assert_eq!(
            node_inputs(&s, &scope, call),
            json!({"second": {"value": "typed"}}),
            "{call}"
        );
    }
    let links = |doc: &GraphDoc| {
        serde_json::to_string(doc)
            .unwrap()
            .matches("\"from\"")
            .count()
    };
    assert_eq!(links(&before) - links(&s.snapshot()), loss.inside + 3);
    undone_in_one_step(&mut s, &before);
}

#[test]
fn a_new_input_takes_over_what_the_inner_port_shows() {
    let mut doc = joined();
    doc["subgraphs"]["sg_join"]["nodes"]["n_int"] =
        json!({"type": "graft.std@1.0/Int", "inputs": {"value": {"value": 7}}});
    doc["subgraphs"]["sg_join"]["nodes"]["n_math"] =
        json!({"type": "graft.std@1.0/Compare", "inputs": {}});
    let mut s = open(doc);
    let within = Scope::Subgraph(sg("sg_join"));
    let port = port_for(&s, &within, "n_int", "value");
    assert_eq!(
        (port.ty.to_string().as_str(), port.default.clone()),
        ("Int", Some(json!(7)))
    );
    assert!(port.widget.is_some(), "the number field comes along");
    let op = port_for(&s, &within, "n_math", "op");
    assert!(
        op.constraints.choices.len() == 6,
        "the choices come along: {:?}",
        op.constraints
    );

    let before = s.snapshot();
    let feeds = Some(InPortRef {
        node: NodeId::new("n_int"),
        port: name("value"),
    });
    let first = change(
        &mut s,
        "sg_join",
        SocketEdit::AddInput {
            port: port.clone(),
            feeds,
        },
    )
    .unwrap();
    assert_eq!(
        node_inputs(&s, &within, "n_int"),
        json!({"value": {"from": format!("$in:{first}")}})
    );
    undone_in_one_step(&mut s, &before);
    s.redo(Origin::Ui).unwrap();
    let second = change(
        &mut s,
        "sg_join",
        SocketEdit::AddInput { port, feeds: None },
    )
    .unwrap();
    assert_eq!((first.as_str(), second.as_str()), ("value", "value_2"));
}

/// A body with the sockets `ins` and `outs`, run by a node of `kind` with `props`.
fn flow(kind: &str, props: Value, ins: &[(&str, &str)], outs: &[(&str, &str)]) -> Session {
    let body = || {
        let inputs: Vec<Value> = ins
            .iter()
            .map(|(n, t)| json!({"name": n, "type": t}))
            .collect();
        let outputs: Vec<Value> = outs
            .iter()
            .map(|(n, t)| json!({"name": n, "type": t}))
            .collect();
        json!({"title": "Body", "inputs": inputs, "outputs": outputs, "nodes": {}})
    };
    open(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_flow": {"type": format!("graft.flow@1.0/{kind}"), "props": props, "inputs": {}}},
        "subgraphs": {"sg_a": body(), "sg_b": body()}}))
}

#[test]
fn sockets_a_flow_node_needs_stay_and_the_message_says_why() {
    let mut s = flow(
        "Retry",
        json!({"body": "sg_a"}),
        &[("attempt", "Int"), ("seed", "Seed"), ("text", "String")],
        &[("accept", "Bool"), ("text", "String")],
    );
    for (input, socket, why) in [
        (true, "attempt", "the number of the attempt"),
        (true, "seed", "its own seed"),
        (false, "accept", "whether to try again"),
    ] {
        let edits = [
            SocketEdit::Remove {
                input,
                name: name(socket),
            },
            SocketEdit::Rename {
                input,
                name: name(socket),
                to: "Other".into(),
            },
        ];
        for edit in edits {
            let err = change(&mut s, "sg_a", edit).unwrap_err();
            assert!(
                err.contains(socket) && err.contains(why) && err.contains("Retry"),
                "{err}"
            );
        }
    }
    change(
        &mut s,
        "sg_a",
        SocketEdit::Remove {
            input: true,
            name: name("text"),
        },
    )
    .unwrap();
    assert_eq!(input_names(&s, "sg_a"), ["attempt", "seed"]);
}

#[test]
fn both_bodies_of_an_if_change_alike() {
    let mut s = flow(
        "If",
        json!({"then": "sg_a", "else": "sg_b"}),
        &[("text", "String")],
        &[("text", "String")],
    );
    let before = s.snapshot();
    change(
        &mut s,
        "sg_b",
        SocketEdit::Rename {
            input: true,
            name: name("text"),
            to: "Words".into(),
        },
    )
    .unwrap();
    assert_eq!(
        (input_names(&s, "sg_a"), input_names(&s, "sg_b")),
        (vec!["words".to_owned()], vec!["words".to_owned()])
    );
    undone_in_one_step(&mut s, &before);
}

#[test]
fn the_outputs_of_a_loop_body_keep_their_prefix() {
    let mut s = flow(
        "Loop",
        json!({"body": "sg_a"}),
        &[("state_text", "String")],
        &[("state_text", "String")],
    );
    // The output that becomes the next round's input keeps that input's name.
    change(
        &mut s,
        "sg_a",
        SocketEdit::Rename {
            input: false,
            name: name("state_text"),
            to: "Story".into(),
        },
    )
    .unwrap();
    assert_eq!(
        (input_names(&s, "sg_a"), output_names(&s, "sg_a")),
        (
            vec!["state_story".to_owned()],
            vec!["state_story".to_owned()]
        )
    );
    let output: SubgraphOutput =
        serde_json::from_value(json!({"name": "line", "type": "String"})).unwrap();
    assert_eq!(
        change(&mut s, "sg_a", SocketEdit::AddOutput(output))
            .unwrap()
            .as_str(),
        "collect_line"
    );
}

#[test]
fn a_map_keeps_the_input_it_goes_over() {
    let mut s = flow(
        "Map",
        json!({"body": "sg_a", "over": ["item"]}),
        &[("item", "String"), ("style", "String")],
        &[("text", "String")],
    );
    assert!(
        change(
            &mut s,
            "sg_a",
            SocketEdit::Remove {
                input: true,
                name: name("item")
            }
        )
        .is_err()
    );
    change(
        &mut s,
        "sg_a",
        SocketEdit::Rename {
            input: true,
            name: name("item"),
            to: "Line".into(),
        },
    )
    .unwrap();
    assert_eq!(
        s.snapshot().nodes[&NodeId::new("n_flow")].props["over"],
        json!(["line"])
    );
    change(
        &mut s,
        "sg_a",
        SocketEdit::Remove {
            input: true,
            name: name("style"),
        },
    )
    .unwrap();
    assert_eq!(input_names(&s, "sg_a"), ["line"]);
}

#[test]
fn saving_pasting_and_unpacking_after_a_change_work() {
    let mut s = open(joined());
    change(
        &mut s,
        "sg_join",
        SocketEdit::Rename {
            input: true,
            name: name("first"),
            to: "Opening".into(),
        },
    )
    .unwrap();
    change(
        &mut s,
        "sg_join",
        SocketEdit::Move {
            input: true,
            name: name("second"),
            by: -1,
        },
    )
    .unwrap();
    let saved = serde_json::to_value(&*s.snapshot()).unwrap();
    let mut s = open(saved.clone());
    assert_eq!(serde_json::to_value(&*s.snapshot()).unwrap(), saved);

    let fragment = s.copy(&Scope::Root, &[NodeId::new("n_a"), NodeId::new("n_call")]);
    let paste = EditOp::Paste {
        scope: Scope::Root,
        fragment,
        at: None,
    };
    let applied = s
        .apply(
            Transaction {
                ops: vec![paste],
                label: None,
                coalesce: None,
            },
            Origin::Ui,
            None,
        )
        .unwrap();
    let (a, call) = (&applied.id_map["n_a"], &applied.id_map["n_call"]);
    assert_eq!(
        node_inputs(&s, &Scope::Root, call),
        json!({"opening": {"from": format!("{a}:value")}, "second": {"value": "typed"}})
    );

    let unpack = EditOp::ExpandSubgraphCall {
        scope: Scope::Root,
        id: NodeId::new("n_call"),
        ids: Default::default(),
    };
    s.apply(
        Transaction {
            ops: vec![unpack],
            label: None,
            coalesce: None,
        },
        Origin::Ui,
        None,
    )
    .unwrap();
    assert_eq!(
        node_inputs(&s, &Scope::Root, "n_join"),
        json!({"parts.0": {"from": "n_a:value"}, "parts.1": {"value": "typed"}, "parts.2": {"from": "n_a:value"}})
    );
    assert_eq!(
        node_inputs(&s, &Scope::Root, "n_read"),
        json!({"value": {"from": "n_join:text"}})
    );
}

// ----- dropdowns -----

/// Options by name, each with the one it was before ("": a new one).
fn options(list: &[(&str, &str)]) -> TextControl {
    let option = |(name, was): &(&str, &str)| ChoiceOption {
        name: (*name).into(),
        was: (!was.is_empty()).then(|| (*was).into()),
    };
    TextControl::Dropdown(list.iter().map(option).collect())
}

/// Applies a control to `first` of "Join" and returns what it said it would do to the values.
fn control(
    s: &mut Session,
    label: Option<&str>,
    control: &TextControl,
    default: Option<&str>,
) -> Result<Vec<(String, String, Becomes)>, String> {
    let at = input_names(s, "sg_join")[0].clone();
    let plan = socket_control(
        &s.snapshot(),
        &sg("sg_join"),
        &name(&at),
        label,
        control,
        default,
    )?;
    s.apply(
        Transaction {
            ops: plan.ops,
            label: None,
            coalesce: None,
        },
        Origin::Ui,
        None,
    )
    .map_err(|e| e.to_string())?;
    Ok(plan
        .changes
        .into_iter()
        .map(|c| (c.node.to_string(), c.from, c.to))
        .collect())
}

/// "Join" called three times: with a text of its own, with another, and with nothing set.
fn three_calls() -> Session {
    let call = |v: Value| json!({"type": "@sub/sg_join", "inputs": v});
    let mut doc = joined();
    doc["nodes"] = json!({"n_a": string("a"), "n_one": call(json!({"first": {"value": "Ada"}})), "n_two": call(json!({"first": {"value": "Bo, \"B\""}})),
        "n_unset": call(json!({})), "n_wired": call(json!({"first": {"from": "n_a:value"}}))});
    doc["subgraphs"]["sg_outer"]["nodes"] = json!({});
    open(doc)
}

fn first(s: &Session, node: &str) -> Value {
    let at = input_names(s, "sg_join")[0].clone();
    node_inputs(s, &Scope::Root, node)[at].clone()
}

#[test]
fn a_text_input_becomes_a_dropdown_and_back() {
    let mut s = three_calls();
    let before = s.snapshot();
    let list = options(&[("Ada", ""), ("Bo, \"B\"", ""), ("零 Ω é", "")]);
    let said = control(&mut s, Some("Who"), &list, Some("Ada")).unwrap();
    assert_eq!(
        said,
        [(
            "n_unset".into(),
            String::new(),
            Becomes::NewDefault(Some("Ada".into()))
        )]
    );
    let port = serde_json::to_value(&s.snapshot().subgraphs[&sg("sg_join")].inputs[0]).unwrap();
    assert_eq!(
        port,
        json!({"name": "who", "type": "String", "label": "Who", "default": "Ada", "widget": {"select": {}}, "constraints": {"choices": ["Ada", "Bo, \"B\"", "零 Ω é"]}})
    );
    assert_eq!(
        first(&s, "n_two"),
        json!({"value": "Bo, \"B\""}),
        "values and wires stay"
    );
    assert_eq!(first(&s, "n_wired"), json!({"from": "n_a:value"}));
    undone_in_one_step(&mut s, &before);

    control(&mut s, None, &TextControl::Lines, Some("x\ny")).unwrap();
    let port = serde_json::to_value(&s.snapshot().subgraphs[&sg("sg_join")].inputs[0]).unwrap();
    assert_eq!(
        port,
        json!({"name": "first", "type": "String", "default": "x\ny", "widget": {"text": {}}, "constraints": {"multiline": true}})
    );
}

#[test]
fn values_follow_a_renamed_option_and_leave_a_removed_one_for_the_default() {
    let mut s = three_calls();
    let list = options(&[("Ada", ""), ("Bo, \"B\"", ""), ("Cy", "")]);
    control(&mut s, None, &list, Some("Ada")).unwrap();
    // Two names swap places: each value follows its own option.
    let said = control(
        &mut s,
        None,
        &options(&[("Bo, \"B\"", "Ada"), ("Ada", "Bo, \"B\""), ("Cy", "Cy")]),
        Some("Bo, \"B\""),
    )
    .unwrap();
    assert_eq!(
        (first(&s, "n_one"), first(&s, "n_two")),
        (json!({"value": "Bo, \"B\""}), json!({"value": "Ada"}))
    );
    assert_eq!(
        said.len(),
        2,
        "the default is the same option under its new name: {said:?}"
    );
    // The option n_two has goes; so does the default.
    let said = control(&mut s, None, &options(&[("Cy", "Cy")]), Some("Cy")).unwrap();
    let cy = || Some("Cy".to_owned());
    assert_eq!(
        said,
        [
            ("n_one".into(), "Bo, \"B\"".into(), Becomes::Default(cy())),
            ("n_two".into(), "Ada".into(), Becomes::Default(cy())),
            (
                "n_unset".into(),
                "Bo, \"B\"".into(),
                Becomes::NewDefault(cy())
            ),
        ]
    );
    assert_eq!(
        (first(&s, "n_one"), first(&s, "n_two")),
        (Value::Null, Value::Null),
        "both show the default"
    );
}

#[test]
fn a_value_that_is_no_option_stays() {
    let mut s = three_calls();
    let said = control(&mut s, None, &options(&[("Cy", "")]), None).unwrap();
    assert_eq!(
        said.iter().filter(|(.., b)| *b == Becomes::Stays).count(),
        2,
        "{said:?}"
    );
    assert_eq!(first(&s, "n_one"), json!({"value": "Ada"}));
}

#[test]
fn bad_lists_are_refused_in_plain_words() {
    let mut s = three_calls();
    let before = s.snapshot();
    let mut refused = |c: TextControl, d: Option<&str>| control(&mut s, None, &c, d).unwrap_err();
    assert_eq!(
        refused(options(&[]), None),
        "A dropdown needs at least one option."
    );
    assert_eq!(
        refused(options(&[("a", ""), (" ", "")]), None),
        "Option 2 has no name."
    );
    assert_eq!(
        refused(options(&[("a", ""), ("b", ""), ("a ", "")]), None),
        "There are two options called “a”."
    );
    assert_eq!(
        refused(options(&[("a", "")]), Some("b")),
        "The default “b” is not one of the options."
    );
    assert_eq!(s.snapshot(), before);
}

#[test]
fn a_recipe_input_offers_the_new_list() {
    let mut s = three_calls();
    control(
        &mut s,
        None,
        &options(&[("Ada", ""), ("Bo", "")]),
        Some("Ada"),
    )
    .unwrap();
    let face: InterfaceInput = serde_json::from_value(
        json!({"name": "person", "type": "String", "default": "Bo", "widget": {"select": {}},
        "constraints": {"choices": ["Ada", "Bo"]}, "bind": ["n_one:first"]}),
    )
    .unwrap();
    s.apply(
        Transaction {
            ops: vec![EditOp::ExposeInput { input: face }],
            label: None,
            coalesce: None,
        },
        Origin::Ui,
        None,
    )
    .unwrap();
    control(
        &mut s,
        Some("Who"),
        &options(&[("Beau", "Bo"), ("Ada", "Ada")]),
        Some("Ada"),
    )
    .unwrap();
    let face = serde_json::to_value(&s.snapshot().interface.inputs[0]).unwrap();
    assert_eq!(
        (
            &face["default"],
            &face["constraints"]["choices"],
            &face["bind"]
        ),
        (
            &json!("Beau"),
            &json!(["Beau", "Ada"]),
            &json!(["n_one:who"])
        )
    );
}
