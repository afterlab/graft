//! Names in a workflow: which edit binds one, and which text stays text.

use crate::*;
use graft_types::asset_names::KnownNames;
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

/// An encoder with a text, and the Asset node.
struct Specs;
impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { name, .. } = ty else {
            return None;
        };
        let port = if name == "Asset" { "asset" } else { "text" };
        let spec = json!({"id": name, "version": "1.0", "title": name, "category": "x", "implementations": [],
            "inputs": [{"name": port, "ty": "String"}]});
        Some(Arc::new(serde_json::from_value(spec).unwrap()))
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

fn binding(id: u8, version: u32) -> AssetBinding {
    let binding = json!({"id": format!("as_{id:032x}"), "version": version, "kind": "character",
        "files": [{"label": "face", "kind": "picture", "sha256": "f".repeat(64)}]});
    serde_json::from_value(binding).unwrap()
}

/// The library: mira is asset 1, tom asset 2, 美咲 asset 3.
fn find(name: &str) -> Option<AssetBinding> {
    let id = match name {
        "mira" => 1,
        "tom" => 2,
        "美咲" => 3,
        _ => return None,
    };
    Some(binding(id, 7))
}

fn library() -> KnownNames {
    KnownNames::new(["mira", "tom", "美咲"].map(|n| (n, ["face"])))
}

fn doc(nodes: Value, assets: Value) -> GraphDoc {
    let doc =
        json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "assets": assets});
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn text(value: &str) -> Value {
    json!({"type": "x.y@1.0/Encode", "inputs": {"text": {"value": value}}})
}

fn session(doc: GraphDoc) -> Session {
    Session::new(doc, Arc::new(Specs), Arc::new(NoModels)).0
}

fn ops(ops: Value) -> Transaction {
    Transaction {
        ops: serde_json::from_value(ops).unwrap(),
        ..Transaction::default()
    }
}

/// The edit with what the library adds to it, as the engine makes it.
fn edit(s: &mut Session, tx: Transaction) {
    let tx = s.with_assets(tx, &library(), &find);
    s.apply(tx, Origin::Ui, None).unwrap();
}

fn write(node: &str, value: &str) -> Transaction {
    ops(json!([{"op": "set_input", "scope": "root", "to": format!("{node}:text"), "value": value}]))
}

fn said(s: &Session, node: &str) -> String {
    let Input::Const { value } =
        &s.snapshot().nodes[&NodeId::new(node)].inputs[&PortName::new("text")]
    else {
        panic!("a text")
    };
    value.as_str().unwrap().to_owned()
}

fn names(s: &Session) -> Vec<(String, u32)> {
    let doc = s.snapshot();
    let table = doc.assets.iter();
    table.map(|(n, b)| (n.clone(), b.version)).collect()
}

fn mira() -> Vec<(String, u32)> {
    vec![("mira".into(), 7)]
}

#[test]
fn a_name_that_is_written_is_bound_in_the_same_step() {
    let mut s = session(doc(json!({"n_a": text("a street")}), json!({})));
    edit(&mut s, write("n_a", "@Mira on a street, and @nobody"));
    assert_eq!(names(&s), mira());
    assert_eq!(said(&s, "n_a"), "@Mira on a street, and @nobody");
    s.undo(Origin::Ui);
    assert_eq!((names(&s), said(&s, "n_a")), (vec![], "a street".into()));
    s.redo(Origin::Ui);
    assert_eq!(names(&s), mira());
}

#[test]
fn a_new_node_and_a_paste_bind_too() {
    let mut s = session(doc(json!({}), json!({})));
    edit(
        &mut s,
        ops(
            json!([{"op": "add_node", "scope": "root", "id": "n_a", "type": "x.y@1.0/Encode",
                             "inputs": {"text": {"value": "@mira"}}}]),
        ),
    );
    assert_eq!(names(&s), mira());
    let paste = json!([{"op": "paste", "scope": "root", "fragment": {"format": "graft.fragment", "nodes": {"n_b": text("@tom")}}}]);
    edit(&mut s, ops(paste));
    assert_eq!(names(&s).len(), 2);
    let node = json!([{"op": "add_node", "scope": "root", "type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "美咲"}}}]);
    edit(&mut s, ops(node));
    assert_eq!(names(&s).len(), 3);
}

#[test]
fn a_word_that_was_there_stays_text() {
    let old = json!({"n_a": text("a cat by @mira"), "n_b": text("a dog")});
    // Another edit, also in the same text, a copy of the node, and an edit after it.
    for tx in [
        write("n_b", "a dog @ 35mm"),
        write("n_a", "a black cat by @mira"),
        write("n_a", "a cat by @mira, photo"),
        ops(
            json!([{"op": "add_node", "scope": "root", "type": "x.y@1.0/Encode", "inputs": {"text": {"value": "a cat by @mira"}}}]),
        ),
    ] {
        let mut s = session(doc(old.clone(), json!({})));
        edit(&mut s, tx);
        assert!(names(&s).is_empty(), "{:?}", s.snapshot().nodes);
        assert!(
            said(&s, "n_a").ends_with("cat by @mira") || said(&s, "n_a").ends_with("@mira, photo")
        );
    }
    // The same name written new, here and in the same text: the old one is marked.
    let mut s = session(doc(old.clone(), json!({})));
    edit(&mut s, write("n_b", "a dog with @mira"));
    assert_eq!(names(&s), mira());
    assert_eq!(said(&s, "n_a"), r"a cat by \@mira");
    s.undo(Origin::Ui);
    assert_eq!(said(&s, "n_a"), "a cat by @mira");
    let mut s = session(doc(old, json!({})));
    edit(&mut s, write("n_a", "@mira and a cat by @mira"));
    assert_eq!(said(&s, "n_a"), r"@mira and a cat by \@mira");
}

#[test]
fn one_workflow_holds_one_version() {
    let bound = json!({"mira": binding(1, 3)});
    let mut s = session(doc(json!({"n_a": text("@mira")}), bound));
    edit(&mut s, write("n_a", "@mira runs, @mira.face"));
    assert_eq!(names(&s), [("mira".to_owned(), 3)]);
    let to = binding(1, 7);
    let update =
        json!([{"op": "bind_asset", "name": "mira", "id": to.id, "version": 7, "asset": to}]);
    s.apply(ops(update), Origin::Ui, None).unwrap();
    assert_eq!(names(&s), mira());
    s.undo(Origin::Ui);
    assert_eq!(names(&s), [("mira".to_owned(), 3)]);
    s.apply(
        ops(json!([{"op": "unbind_asset", "name": "mira"}])),
        Origin::Ui,
        None,
    )
    .unwrap();
    assert!(names(&s).is_empty());
    let unknown = json!([{"op": "bind_asset", "name": "mira", "id": "as_1", "version": 1}]);
    assert!(s.apply(ops(unknown), Origin::Ui, None).is_err());
}

#[test]
fn a_paste_fits_the_names_of_the_document() {
    let other = session(doc(
        json!({"n_a": text(r"@mira and \@mira and @tom.face"),
               "n_b": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}}}),
        json!({"mira": binding(9, 1), "tom": binding(2, 5), "left": binding(8, 1)}),
    ));
    let fragment = other.copy(&Scope::Root, &[NodeId::new("n_a"), NodeId::new("n_b")]);
    assert_eq!(fragment.assets.keys().collect::<Vec<_>>(), ["mira", "tom"]);
    // Here mira is another asset, tom goes by thomas, and one text says @mira_2.
    let mut s = session(doc(
        json!({"n_o": text("@mira, @thomas, @mira_2")}),
        json!({"mira": binding(1, 7), "thomas": binding(2, 4)}),
    ));
    let before = s.snapshot().clone();
    let paste = Transaction {
        ops: vec![EditOp::Paste {
            scope: Scope::Root,
            fragment,
            at: None,
        }],
        ..Transaction::default()
    };
    edit(&mut s, paste);
    assert_eq!(said(&s, "n_a"), r"@mira_2 and \@mira and @thomas.face");
    assert_eq!(said(&s, "n_o"), r"@mira, @thomas, \@mira_2");
    let expected = [("mira", 7), ("mira_2", 1), ("thomas", 4)];
    assert_eq!(names(&s), expected.map(|(n, v)| (n.to_owned(), v)));
    let node = &s.snapshot().nodes[&NodeId::new("n_b")];
    assert_eq!(
        node.inputs[&PortName::new("asset")],
        Input::Const {
            value: json!("mira_2")
        }
    );
    let after = s.snapshot().clone();
    s.undo(Origin::Ui);
    assert_eq!(s.snapshot(), before);
    s.redo(Origin::Ui);
    assert_eq!(s.snapshot(), after);
}

#[test]
fn names_nothing_uses_are_not_saved() {
    let table = json!({"mira": binding(1, 7), "tom": binding(2, 5), "place": binding(3, 1)});
    let node = json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "Tom"}}});
    let mut d = doc(json!({"n_a": text("@MIRA.face"), "n_b": node}), table);
    d.drop_unused_assets();
    assert_eq!(d.assets.keys().collect::<Vec<_>>(), ["mira", "tom"]);
    assert!(
        !json!(doc(json!({}), json!({})))
            .as_object()
            .unwrap()
            .contains_key("assets")
    );
}

/// "Choose another…" and "Use the new name": every mention goes over, and what read like the new name stays text.
#[test]
fn a_name_goes_over_to_another_asset_everywhere() {
    let node = json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}});
    let nodes = json!({"n_a": text("@Mira and (@mira.face:1.2), \\@mira, not @tom"), "n_b": text("@mira.voice"), "n_c": node});
    let mut s = session(doc(nodes, json!({"mira": binding(1, 7)})));
    let ops = s.snapshot().swap_asset("mira", "tom", &binding(2, 7));
    let tx = Transaction {
        ops,
        ..Transaction::default()
    };
    edit(&mut s, tx);
    assert_eq!(names(&s), [("tom".to_owned(), 7)]);
    assert_eq!(
        said(&s, "n_a"),
        "@tom and (@tom.face:1.2), \\@mira, not \\@tom"
    );
    // Mira has no file "voice": that was a word behind the name.
    assert_eq!(said(&s, "n_b"), "@tom.voice");
    let Input::Const { value } =
        &s.snapshot().nodes[&NodeId::new("n_c")].inputs[&PortName::new("asset")]
    else {
        panic!("a name")
    };
    assert_eq!(value, "tom");
    s.undo(Origin::Ui);
    assert_eq!(names(&s), mira());
    assert_eq!(said(&s, "n_b"), "@mira.voice");
}

/// "Write as plain words": the name leaves the table, or the text is marked while another one needs the name.
#[test]
fn a_name_becomes_plain_words_in_one_text() {
    let table = json!({"mira": binding(1, 7)});
    let at = |node: &str| InPortRef {
        node: NodeId::new(node),
        port: PortName::new("text"),
    };
    let both = json!({"n_a": text("@mira walks"), "n_b": text("@mira sits")});
    let mut s = session(doc(both, table));
    for (node, want, left) in [("n_a", "\\@mira walks", 1), ("n_b", "@mira sits", 0)] {
        let ops = s.snapshot().asset_as_words(&Scope::Root, &at(node), "mira");
        let tx = Transaction {
            ops,
            ..Transaction::default()
        };
        edit(&mut s, tx);
        assert_eq!((said(&s, node), names(&s).len()), (want.to_owned(), left));
    }
}

/// The names in a prompt bring what the socket for references needs, so it is not missing.
#[test]
fn names_fill_the_socket_for_references() {
    struct Takes;
    impl SpecSource for Takes {
        fn spec(&self, _: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
            let spec = json!({"id": "Encode", "version": "1.0", "title": "Encode", "category": "x", "implementations": [],
                "inputs": [{"name": "text", "ty": "String"}, {"name": "image", "ty": "Image"}, {"name": "sound", "ty": "Audio"}],
                "names_in": ["text"], "references": {"shape": "slots", "picture": ["image"], "sound": ["sound"]}});
            Some(Arc::new(serde_json::from_value(spec).unwrap()))
        }
        fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
            None
        }
    }
    let missing = |words: &str| -> Vec<String> {
        let doc = doc(json!({"n": text(words)}), json!({"mira": binding(1, 7)}));
        let found = Session::new(doc, Arc::new(Takes), Arc::new(NoModels))
            .0
            .validate();
        let found = found.0.into_iter().filter(|d| d.code == "input.required");
        found.filter_map(|d| Some(d.port?.to_string())).collect()
    };
    assert_eq!(missing("a pier"), ["image", "sound"]);
    assert_eq!(
        missing("@mira on a pier"),
        ["sound"],
        "she has a picture and no voice"
    );
}
