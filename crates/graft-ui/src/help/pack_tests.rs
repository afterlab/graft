//! A published subgraph after its sockets changed: the node in the pack has the ports of the subgraph's call card
//! and gives the same result, however the sockets came to be.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use graft_compile::{
    CompileOptions, InputDir, JsonSeedState, ModelResolver, PlanInput, ResolvedModel, Targets,
    compile,
};
use graft_graph::options::{ChoiceOption, TextControl, socket_control};
use graft_graph::sockets::{SocketEdit, socket_edit};
use graft_graph::{EditOp, GraphDoc, ModelTypes, Origin, Session, Transaction, resolve_spec};
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder, flow_manifest, std_manifest};
use graft_types::{ArchId, ModelRef, NodeSpec, PluginName, PortName, SubgraphId};
use serde_json::{Value, json};

use super::pack::{PACK_NAME, publish};

struct NoModels;

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

/// A data folder of its own, removed at the end.
struct Root(PathBuf);

impl Root {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-pack-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sg() -> SubgraphId {
    SubgraphId::new("sg_join")
}

fn name(n: &str) -> PortName {
    PortName::new(n)
}

/// "Join": `first`, a dash and `second` in one text, through a subgraph of its own. A string node is free inside.
fn workflow() -> Session {
    let doc: GraphDoc = serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_call": {"type": "@sub/sg_join", "inputs": {"first": {"value": "a"}, "second": {"value": "b"}}}},
        "subgraphs": {
            "sg_join": {"title": "Join",
                "inputs": [{"name": "first", "type": "String", "default": ""}, {"name": "second", "type": "String", "default": "z"}],
                "outputs": [{"name": "text", "type": "String", "from": "n_tail:text"}],
                "nodes": {
                    "n_tail": {"type": "@sub/sg_tail", "inputs": {"head": {"from": "$in:first"}, "tail": {"from": "$in:second"}}},
                    "n_free": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "free"}}},
                }},
            "sg_tail": {"title": "Tail",
                "inputs": [{"name": "head", "type": "String"}, {"name": "tail", "type": "String"}],
                "outputs": [{"name": "text", "type": "String", "from": "n_join:text"}],
                "nodes": {"n_join": {"type": "graft.std@1.0/StringConcat", "inputs": {
                    "parts.0": {"from": "$in:head"}, "parts.1": {"value": "-"}, "parts.2": {"from": "$in:tail"}}}}},
        },
    }))
    .unwrap();
    Session::new(doc, Arc::new(registry(None)), Arc::new(NoModels)).0
}

fn registry(root: Option<&Path>) -> NodeRegistry {
    let shipped = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/plugins"));
    let dirs: Vec<PathBuf> = std::iter::once(shipped)
        .chain(root.map(Path::to_path_buf))
        .collect();
    NodeRegistry::load(vec![std_manifest(), flow_manifest()], &dirs).unwrap()
}

fn apply(s: &mut Session, ops: Vec<EditOp>) {
    s.apply(
        Transaction {
            ops,
            label: None,
            coalesce: None,
        },
        Origin::Ui,
        None,
    )
    .unwrap();
}

fn change(s: &mut Session, edit: SocketEdit) -> PortName {
    let plan = socket_edit(&s.snapshot(), &sg(), edit).unwrap();
    apply(s, plan.ops);
    plan.name
}

/// What a node of type `ty` gives for `inputs`, and what the compiler warns of.
fn result(
    doc: &GraphDoc,
    ty: &str,
    inputs: &Value,
    output: &str,
    specs: &NodeRegistry,
) -> (Value, Vec<String>) {
    let mut consumer = doc.clone();
    consumer.nodes = serde_json::from_value(json!({
        "n_it": {"type": ty, "inputs": inputs},
        "n_show": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": format!("n_it:{output}")}}},
    }))
    .unwrap();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &NoModels,
        files: &InputDir::new(PathBuf::new()),
        folder: &StdFolder::new(BankSource::new(Vec::new())),
        impl_hashes: &["graft.std", "graft.flow"]
            .map(|p| (PluginName::new(p), "test".to_owned()))
            .into(),
        environments: &BTreeMap::new(),
    };
    let plan = compile(&consumer, specs, &opts).unwrap_or_else(|d| panic!("{ty}: {d:?}"));
    let show = plan
        .nodes
        .iter()
        .find(|n| n.path.0 == "n_show")
        .expect("the preview runs");
    let PlanInput::Const(value) = &show.inputs[&name("value")] else {
        panic!("{ty}: {:?} is not known before the run", show.inputs)
    };
    (
        serde_json::to_value(value).unwrap(),
        plan.diagnostics
            .0
            .iter()
            .map(|d| d.message.clone())
            .collect(),
    )
}

/// The ports of a card: name, label, type, default, control, limits, and whether it may stay empty.
fn ports(spec: &NodeSpec) -> Value {
    let inputs: Vec<_> = spec
        .inputs
        .iter()
        .map(|p| {
            json!([
                p.name,
                p.label,
                p.ty,
                p.default,
                p.widget,
                p.constraints,
                p.optional
            ])
        })
        .collect();
    let outputs: Vec<_> = spec
        .outputs
        .iter()
        .map(|p| json!([p.name, p.label, p.ty]))
        .collect();
    json!([inputs, outputs])
}

/// Publishes the subgraph as it is now and compares the node with the subgraph's own call card. Returns the
/// sockets that are gone since the last time.
fn publish_and_compare(
    s: &Session,
    root: &Root,
    inputs: Value,
    output: &str,
    want: &str,
) -> Vec<String> {
    let doc = s.snapshot();
    let done = publish(&doc, &sg(), &root.0).unwrap();
    let specs = registry(Some(&root.0));
    assert!(
        specs
            .disabled()
            .iter()
            .all(|d| d.name.as_str() != PACK_NAME),
        "{:?}",
        specs.disabled()
    );
    let published = format!("{PACK_NAME}@1.0/Join");
    let call = graft_graph::sockets::call_spec(&doc, &sg(), &doc.subgraphs[&sg()], &|ty| {
        resolve_spec(&specs, &NoModels, ty)
    });
    let node = resolve_spec(&specs, &NoModels, &published.parse().unwrap())
        .expect("the published node is known");
    assert_eq!(ports(&node), ports(&call), "the same card");
    let (call, node) = (
        result(&doc, "@sub/sg_join", &inputs, output, &specs),
        result(&doc, &published, &inputs, output, &specs),
    );
    assert_eq!(call, node, "the same result");
    assert!(
        node.0.to_string().contains(want),
        "{} is not {want}",
        node.0
    );
    let page = std::fs::read_to_string(root.0.join(PACK_NAME).join("docs/nodes/Join.md")).unwrap();
    let listed: Vec<_> = page
        .lines()
        .filter_map(|l| l.strip_prefix("- **")?.split_once("**"))
        .map(|(n, _)| n.to_owned())
        .collect();
    let g = &doc.subgraphs[&sg()];
    let label = |n: &PortName, l: &Option<String>| l.clone().unwrap_or_else(|| n.to_string());
    let shown: Vec<_> = g
        .inputs
        .iter()
        .map(|p| label(&p.name, &p.label))
        .chain(g.outputs.iter().map(|p| label(&p.name, &p.label)))
        .collect();
    assert_eq!(listed, shown, "the help page lists the sockets it has now");
    done.gone
}

#[test]
fn it_follows_every_change_of_its_sockets() {
    let (mut s, root) = (workflow(), Root::new("sockets"));
    assert_eq!(
        publish_and_compare(
            &s,
            &root,
            json!({"first": {"value": "a"}, "second": {"value": "b"}}),
            "text",
            "\"a-b\""
        ),
        [""; 0]
    );

    // Added: an input wired to a free node, one wired to nothing yet, and an output.
    let port = serde_json::from_value(
        json!({"name": "third", "type": "String", "default": "c", "label": "Third"}),
    )
    .unwrap();
    change(
        &mut s,
        SocketEdit::AddInput {
            port,
            feeds: Some("n_free:value".parse().unwrap()),
        },
    );
    let port = serde_json::from_value(json!({"name": "idle", "type": "Int"})).unwrap();
    change(&mut s, SocketEdit::AddInput { port, feeds: None });
    let out =
        serde_json::from_value(json!({"name": "extra", "type": "String", "from": "n_free:value"}))
            .unwrap();
    change(&mut s, SocketEdit::AddOutput(out));
    assert_eq!(
        publish_and_compare(
            &s,
            &root,
            json!({"third": {"value": "new"}, "idle": {"value": 3}}),
            "extra",
            "\"new\""
        ),
        [""; 0]
    );

    // Renamed and moved.
    let first = change(
        &mut s,
        SocketEdit::Rename {
            input: true,
            name: name("first"),
            to: "Opening words".into(),
        },
    );
    let text = change(
        &mut s,
        SocketEdit::Rename {
            input: false,
            name: name("text"),
            to: "Whole text".into(),
        },
    );
    change(
        &mut s,
        SocketEdit::Move {
            input: true,
            name: first.clone(),
            by: 2,
        },
    );
    change(
        &mut s,
        SocketEdit::Move {
            input: false,
            name: text.clone(),
            by: 1,
        },
    );
    assert_eq!(
        publish_and_compare(
            &s,
            &root,
            json!({first.as_str(): {"value": "x"}, "idle": {"value": 3}}),
            text.as_str(),
            "\"x-z\""
        ),
        ["First", "Text"]
    );

    // Removed.
    change(
        &mut s,
        SocketEdit::Remove {
            input: true,
            name: name("idle"),
        },
    );
    change(
        &mut s,
        SocketEdit::Remove {
            input: false,
            name: name("extra"),
        },
    );
    assert_eq!(
        publish_and_compare(
            &s,
            &root,
            json!({first.as_str(): {"value": "y"}}),
            text.as_str(),
            "\"y-z\""
        ),
        ["Idle", "Extra"]
    );

    // A dropdown.
    let option = |v: &str| ChoiceOption {
        was: None,
        name: v.to_owned(),
    };
    let control = TextControl::Dropdown(vec![option("Ada"), option("Bo, the \"second\"")]);
    let plan = socket_control(
        &s.snapshot(),
        &sg(),
        &first,
        Some("Who"),
        &control,
        Some("Ada"),
    )
    .unwrap();
    let who = plan.name.clone();
    apply(&mut s, plan.ops);
    assert_eq!(
        publish_and_compare(&s, &root, json!({}), text.as_str(), "\"Ada-z\""),
        ["Opening words"]
    );
    assert_eq!(
        publish_and_compare(
            &s,
            &root,
            json!({who.as_str(): {"value": "Bo, the \"second\""}}),
            text.as_str(),
            "second"
        ),
        [""; 0]
    );
}

#[test]
fn a_page_the_user_wrote_stays() {
    let (mut s, root) = (workflow(), Root::new("page"));
    publish(&s.snapshot(), &sg(), &root.0).unwrap();
    let page = root.0.join(PACK_NAME).join("docs/nodes/Join.md");
    std::fs::write(&page, "# Join\n\nMine.\n").unwrap();
    change(
        &mut s,
        SocketEdit::Remove {
            input: true,
            name: name("second"),
        },
    );
    publish(&s.snapshot(), &sg(), &root.0).unwrap();
    assert_eq!(std::fs::read_to_string(&page).unwrap(), "# Join\n\nMine.\n");
}
