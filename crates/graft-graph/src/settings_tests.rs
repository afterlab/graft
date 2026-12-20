//! Outputs that follow a setting (`OutPortSpec::when`): types, links, validation and typing agree.

use crate::*;
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct Specs(Vec<Arc<NodeSpec>>);

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { name, .. } = ty else {
            return None;
        };
        self.0.iter().find(|s| &s.id == name).cloned()
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

/// `Split` gives `dark` and `light` by its `keep`; `Text` makes a text; `Show` reads a picture.
fn specs() -> Arc<Specs> {
    let spec = |v: Value| Arc::new(serde_json::from_value::<NodeSpec>(v).expect("a spec"));
    Arc::new(Specs(vec![
        spec(
            json!({"id": "Split", "version": "1.0", "title": "Split", "category": "demo", "implementations": [],
            "inputs": [{"name": "keep", "ty": "String", "default": "both",
                        "constraints": {"choices": ["both", "dark", "light"], "choice_aliases": {"shadows": "dark"}}}],
            "outputs": [{"name": "dark", "ty": "Image", "when": {"keep": ["both", "dark"]}, "aliases": ["black"]},
                        {"name": "light", "ty": "Image", "when": {"keep": ["both", "light"]}},
                        {"name": "text", "ty": "String"}]}),
        ),
        spec(
            json!({"id": "Text", "version": "1.0", "title": "Text", "category": "demo", "implementations": [],
            "outputs": [{"name": "text", "ty": "String"}]}),
        ),
        spec(
            json!({"id": "Show", "version": "1.0", "title": "Show", "category": "demo", "implementations": [],
            "inputs": [{"name": "image", "ty": "Image"}]}),
        ),
    ]))
}

fn session(keep: Value) -> Session {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": {
        "n_text": {"type": "acme.demo@1.0/Text", "inputs": {}},
        "n_split": {"type": "acme.demo@1.0/Split", "inputs": {"keep": keep}},
        "n_show": {"type": "acme.demo@1.0/Show", "inputs": {"image": {"from": "n_split:light"}}}
    }});
    let doc = GraphDoc::load(&doc.to_string()).expect("a document");
    Session::new(doc, specs(), Arc::new(NoModels)).0
}

fn outputs(s: &Session) -> Vec<String> {
    let ports = s.port_types(&Scope::Root, &NodeId::new("n_split"));
    ports.outputs.iter().map(|(p, _)| p.to_string()).collect()
}

fn edit(s: &mut Session, op: Value) -> Result<Applied, EditError> {
    let tx: Transaction = serde_json::from_value(json!({"ops": [op]})).expect("a transaction");
    s.apply(tx, Origin::Ui, None)
}

fn keep(value: &str) -> Value {
    json!({"op": "set_input", "scope": "root", "to": "n_split:keep", "value": value})
}

#[test]
fn a_node_has_the_outputs_of_its_setting() {
    for (set, has) in [
        (json!({"value": "both"}), &["dark", "light", "text"][..]),
        (json!({"value": null}), &["dark", "light", "text"]),
        (json!({"value": "dark"}), &["dark", "text"]),
        (json!({"value": "light"}), &["light", "text"]),
        // Its former name; a link, which only the run knows; a value the input does not offer.
        (json!({"value": "shadows"}), &["dark", "text"]),
        (json!({"from": "n_text:text"}), &["dark", "light", "text"]),
        (json!({"value": "grey"}), &["dark", "light", "text"]),
    ] {
        assert_eq!(outputs(&session(set.clone())), has, "{set}");
    }
}

#[test]
fn a_link_from_a_hidden_output_stays_and_comes_back() {
    let mut s = session(json!({"value": "both"}));
    let before = s.snapshot().to_json_pretty();
    assert!(!s.validate().has_errors());
    let applied = edit(&mut s, keep("dark")).expect("a setting");
    let [problem] = &applied.diagnostics[..] else {
        panic!("{:?}", applied.diagnostics);
    };
    assert_eq!(problem.code, "output.hidden");
    assert_eq!(
        problem.message,
        "image is linked from light of n_split, which is there only when keep is both or light"
    );
    assert_eq!(problem.node, Some(NodeId::new("n_show")));
    let show = s
        .snapshot()
        .node(&Scope::Root, &NodeId::new("n_show"))
        .unwrap()
        .clone();
    assert!(
        matches!(show.inputs.get(&PortName::new("image")), Some(Input::Link { from }) if from.to_string() == "n_split:light")
    );

    // The fix of the problem is the setting; so is undo.
    let fix = problem.fix.clone().expect("one click");
    assert_eq!(fix.label.as_deref(), Some("Set keep to both"));
    s.apply(fix, Origin::Ui, None).expect("the fix");
    assert!(!s.validate().has_errors());
    assert_eq!(s.snapshot().to_json_pretty(), before);
}

#[test]
fn a_new_link_from_a_hidden_output_is_refused_with_the_setting_it_needs() {
    let mut s = session(json!({"value": "light"}));
    let link = |port: &str| json!({"op": "connect", "scope": "root", "from": format!("n_split:{port}"), "to": "n_show:image"});
    let why = edit(&mut s, link("dark")).unwrap_err().to_string();
    assert_eq!(
        why,
        "node n_split gives its output dark only when keep is both or dark; set that first"
    );
    edit(&mut s, keep("both")).expect("a setting");
    edit(&mut s, link("dark")).expect("it is there now");
}

#[test]
fn an_old_name_of_a_hidden_output_is_still_understood() {
    let mut s = session(json!({"value": "light"}));
    let link =
        json!({"op": "connect", "scope": "root", "from": "n_split:black", "to": "n_show:image"});
    let why = edit(&mut s, link).unwrap_err();
    assert!(matches!(why, EditError::HiddenOutput { port, .. } if port.as_str() == "dark"));
}
