//! Documents written with an older major or an old name of a node, port or choice.

use super::*;
use crate::SpecSource;
use serde_json::{Value, json};
use std::sync::Arc;

/// The nodes and subgraph nodes of the plugin `acme.demo`, from JSON.
struct Specs(Vec<Arc<NodeSpec>>, Vec<(SubgraphNodeSpec, Arc<GraphDoc>)>);

impl Specs {
    fn new(nodes: Value) -> Self {
        let nodes: Vec<Value> = serde_json::from_value(nodes).expect("a list");
        let spec = |mut n: Value| {
            let base = json!({"title": n["id"], "category": "demo", "implementations": []});
            let n = n.as_object_mut().expect("a node");
            for (k, v) in base.as_object().expect("an object") {
                n.entry(k.clone()).or_insert_with(|| v.clone());
            }
            Arc::new(serde_json::from_value(json!(n)).expect("a spec"))
        };
        Self(nodes.into_iter().map(spec).collect(), Vec::new())
    }

    fn graph(mut self, spec: Value, doc: GraphDoc) -> Self {
        let spec = serde_json::from_value(spec).expect("a subgraph node");
        self.1.push((spec, Arc::new(doc)));
        self
    }
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let plugin = PluginName::new("acme.demo");
        self.0.iter().find(|s| &spec_ref(&plugin, s) == ty).cloned()
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
    fn versions(&self, _: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        self.0.iter().filter(|s| s.id == name).cloned().collect()
    }
    fn subgraph_versions(&self, _: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        let graphs = self.1.iter().filter(|(s, _)| s.id == name);
        graphs.map(|(s, _)| s.clone()).collect()
    }
    fn renamed(&self, _: &PluginName, name: &str) -> Option<String> {
        let is = |aliases: &[String]| aliases.iter().any(|a| a == name);
        let node = self.0.iter().find(|s| is(&s.aliases)).map(|s| &s.id);
        let graph = self.1.iter().find(|(s, _)| is(&s.aliases));
        node.or(graph.map(|(s, _)| &s.id)).cloned()
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        let NodeTypeRef::Plugin { name, version, .. } = ty else {
            return None;
        };
        let graphs = self.1.iter();
        let mut fits = graphs.filter(|(s, _)| {
            s.id == *name && s.version.major == version.major && s.version >= *version
        });
        fits.next().map(|(_, doc)| doc.clone())
    }
}

fn doc(v: Value) -> GraphDoc {
    let mut v = v;
    v["format"] = json!("graft.graph");
    v["version"] = json!(1);
    v["id"] = json!("d");
    GraphDoc::load(&v.to_string()).expect("a document")
}

#[test]
fn rename_input_keeps_recipe_fields_reroutes_and_row_heights() {
    let specs = Specs::new(json!([
        {"id": "Source", "version": "1.0", "outputs": [{"name": "value", "ty": "Int"}]},
        {"id": "Clip", "version": "2.0",
         "inputs": [{"name": "frames", "ty": "Int"}, {"name": "parts", "ty": "Int", "variadic": {"min": 0}}],
         "migrations": [{"from": 1, "ops": [{"op": "rename_input", "from": "length", "to": "frames"},
                                            {"op": "rename_input", "from": "values", "to": "parts"}]}]}
    ]));
    let text = |node: &str, frames: &str, parts: &str| {
        doc(json!({
            "nodes": {
                "n_src": {"type": "acme.demo@1.0/Source", "inputs": {}},
                "n_a": {"type": format!("acme.demo@{node}/Clip"), "inputs": {frames: {"value": 8}, format!("{parts}.1"): {"from": "n_src:value"}}},
                "n_b": {"type": format!("acme.demo@{node}/Clip"), "inputs": {frames: {"from": "n_src:value"}}}
            },
            "interface": {"inputs": [{"name": "length", "type": "Int", "bind": [format!("n_a:{frames}"), "n_src:length"]}]},
            "layout": {"root": {
                "nodes": {"n_a": {"pos": [0.0, 0.0], "rows": {frames: 40.0}}},
                "reroutes": {"r_one": [1.0, 2.0]},
                "routes": {format!("n_b:{frames}"): ["r_one"], format!("n_a:{parts}.1"): ["r_one"]}
            }}
        }))
    };
    let mut old = text("1.0", "length", "values");
    migrate_document(&mut old, &specs);
    assert_eq!(old, text("2.0", "frames", "parts"));
}

/// `Trim` is `TrimAudio` now, with another name for each kind of port and for a choice.
fn renamed() -> Specs {
    Specs::new(json!([
        {"id": "Source", "version": "1.0", "outputs": [{"name": "value", "ty": "Int"}]},
        {"id": "TrimAudio", "version": "1.1", "aliases": ["Trim"],
         "inputs": [{"name": "frames", "ty": "Int", "default": 1, "aliases": ["length", "count"]},
                    {"name": "parts", "ty": "Int", "variadic": {"min": 0}, "aliases": ["values"]},
                    {"name": "order", "ty": "String", "default": "score",
                     "constraints": {"choices": ["score", "left_right"], "choice_aliases": {"left_to_right": "left_right"}}}],
         "outputs": [{"name": "segments", "ty": "Int", "aliases": ["clips"]}]},
        {"id": "Order", "version": "1.2",
         "inputs": [{"name": "orders", "ty": "List<String>",
                     "constraints": {"choices": ["score", "left_right"], "choice_aliases": {"left_to_right": "left_right"}}}]}
    ]))
}

/// One node of each old and new name, linked, in a recipe, with reroutes and row heights, at the root and in a
/// subgraph.
fn trims(ty: &str, frames: &str, parts: &str, order: &str, segments: &str) -> GraphDoc {
    let ty = format!("acme.demo@{ty}");
    let part = format!("{parts}.1");
    let nodes = json!({
        "n_src": {"type": "acme.demo@1.0/Source", "inputs": {}},
        "n_a": {"type": ty, "inputs": {frames: {"value": 8}, &part: {"from": "n_src:value"}, "order": {"value": order}}},
        "n_b": {"type": ty, "inputs": {frames: {"from": format!("n_a:{segments}")}}}
    });
    let layout = json!({
        "nodes": {"n_a": {"pos": [0.0, 0.0], "rows": {frames: 40.0}}},
        "reroutes": {"r_one": [1.0, 2.0]},
        "routes": {format!("n_b:{frames}"): ["r_one"], format!("n_a:{part}"): ["r_one"]}
    });
    doc(json!({
        "nodes": nodes,
        "subgraphs": {"sg_one": {"title": "One", "inputs": [], "nodes": nodes,
                                 "outputs": [{"name": "out", "type": "Int", "from": format!("n_b:{segments}")}]}},
        "interface": {"inputs": [{"name": "length", "type": "Int", "bind": [format!("n_a:{frames}")]}],
                      "outputs": [{"name": "clips", "from": format!("n_b:{segments}")}]},
        "layout": {"root": layout, "sg_one": layout}
    }))
}

#[test]
fn every_old_name_becomes_the_current_one() {
    let now = trims("1.1/TrimAudio", "frames", "parts", "left_right", "segments");
    for frames in ["length", "count"] {
        let mut old = trims("1.0/Trim", frames, "values", "left_to_right", "clips");
        let migrated = migrate_document(&mut old, &renamed());
        assert_eq!(old, now);
        assert_eq!(migrated.len(), 4);
        let said = migrated[0].message();
        assert_eq!(
            said,
            format!(
                "n_a was upgraded from acme.demo@1.0/Trim to acme.demo@1.1/TrimAudio: order: \"left_to_right\" is now \"left_right\"; {frames} is now frames; values is now parts; output clips is now segments"
            )
        );
    }
    let mut again = now.clone();
    assert_eq!(migrate_document(&mut again, &renamed()), []);
    assert_eq!(again, now);
}

/// A document that uses no old name keeps its minor version: opening it changes nothing.
#[test]
fn a_document_without_old_names_stays_as_it_is() {
    let text = json!({"nodes": {"n_a": {"type": "acme.demo@1.0/TrimAudio", "inputs": {"frames": {"value": 2}, "other": {"value": 3}}}}});
    let mut old = doc(text.clone());
    assert_eq!(migrate_document(&mut old, &renamed()), []);
    assert_eq!(old, doc(text));
}

#[test]
fn the_new_name_wins_over_the_old_one() {
    let mut old = doc(json!({
        "nodes": {"n_src": {"type": "acme.demo@1.0/Source", "inputs": {}},
                  "n_a": {"type": "acme.demo@1.1/TrimAudio", "inputs": {"length": {"from": "n_src:value"}, "frames": {"value": 2}}}},
        "interface": {"inputs": [{"name": "n", "type": "Int", "bind": ["n_a:length", "n_a:frames"]}]},
        "layout": {"root": {"reroutes": {"r_one": [1.0, 2.0]}, "routes": {"n_a:length": ["r_one"]}}}
    }));
    let migrated = migrate_document(&mut old, &renamed());
    let node = &old.nodes[&NodeId::new("n_a")];
    assert_eq!(
        serde_json::to_value(&node.inputs).expect("json"),
        json!({"frames": {"value": 2}})
    );
    assert_eq!(old.interface.inputs[0].bind.len(), 1);
    assert!(old.layout.0["root"].routes.is_empty());
    assert_eq!(
        migrated[0].message(),
        "n_a was brought up to date: length was left out, because frames is set too; length is now frames"
    );
}

#[test]
fn a_list_of_choices_is_renamed_item_by_item() {
    let mut old = doc(json!({"nodes": {"n_a": {"type": "acme.demo@1.0/Order",
        "inputs": {"orders": {"value": ["left_to_right", "score"]}}}}}));
    migrate_document(&mut old, &renamed());
    let node = serde_json::to_value(&old.nodes[&NodeId::new("n_a")]).expect("json");
    assert_eq!(
        node,
        json!({"type": "acme.demo@1.2/Order", "inputs": {"orders": {"value": ["left_right", "score"]}}})
    );
}

/// A migration that retypes a node gives it the names of its new type as well.
#[test]
fn a_retyped_node_gets_the_names_of_its_new_type() {
    let mut specs = renamed();
    let more = Specs::new(json!([
        {"id": "Cut", "version": "2.0", "migrations": [{"from": 1, "ops": [{"op": "retype", "to": "acme.demo@1.0/Trim"}]}]},
        {"id": "Lost", "version": "2.0", "migrations": [{"from": 1, "ops": [{"op": "add_input", "name": "x", "value": 1}, {"op": "retype", "to": "nothing"}]}]}
    ]));
    specs.0.extend(more.0);
    let mut old = doc(json!({"nodes": {
        "n_a": {"type": "acme.demo@1.0/Cut", "inputs": {"length": {"value": 5}}},
        "n_b": {"type": "acme.demo@1.0/Lost", "inputs": {}}
    }}));
    migrate_document(&mut old, &specs);
    assert_eq!(
        serde_json::to_value(&old.nodes).expect("json"),
        json!({"n_a": {"type": "acme.demo@1.1/TrimAudio", "inputs": {"frames": {"value": 5}}},
               "n_b": {"type": "acme.demo@1.0/Lost", "inputs": {}}})
    );
}

/// A node made of a graph: its id, ports and choices by alias, and migrations from an older major.
#[test]
fn a_subgraph_node_is_renamed_and_migrated_like_any_other() {
    let inside = doc(json!({
        "nodes": {"n_t": {"type": "acme.demo@1.1/TrimAudio", "inputs": {}}},
        "interface": {
            "inputs": [{"name": "amount", "type": "Int", "default": 1, "aliases": ["strength"], "bind": ["n_t:frames"]},
                       {"name": "order", "type": "String", "default": "score", "bind": ["n_t:order"],
                        "constraints": {"choices": ["score", "left_right"], "choice_aliases": {"left_to_right": "left_right"}}}],
            "outputs": [{"name": "result", "aliases": ["image"], "from": "n_t:segments"}]}
    }));
    let specs = renamed()
        .graph(
            json!({"id": "Detail", "version": "2.1", "file": "", "aliases": ["FaceDetail"],
                   "migrations": [{"from": 1, "ops": [{"op": "rename_input", "from": "power", "to": "strength"}]}]}),
            inside,
        );
    let text = |ty: &str, amount: &str, order: &str, result: &str| {
        doc(json!({
            "nodes": {"n_d": {"type": ty, "inputs": {amount: {"value": 3}, "order": {"value": order}}},
                      "n_t": {"type": "acme.demo@1.1/TrimAudio", "inputs": {"frames": {"from": format!("n_d:{result}")}}}},
            "interface": {"inputs": [{"name": "a", "type": "Int", "bind": [format!("n_d:{amount}")]}]}
        }))
    };
    let now = text("acme.demo@2.1/Detail", "amount", "left_right", "result");
    for (ty, amount) in [
        ("acme.demo@2.0/Detail", "strength"),
        ("acme.demo@2.0/FaceDetail", "strength"),
        ("acme.demo@1.0/FaceDetail", "power"),
    ] {
        let mut old = text(ty, amount, "left_to_right", "image");
        migrate_document(&mut old, &specs);
        assert_eq!(old, now, "{ty}");
    }
}

/// A session over `now`, so that an edit by an old name has something to edit.
fn session() -> crate::Session {
    let now = trims("1.1/TrimAudio", "frames", "parts", "left_right", "segments");
    let (session, report) = crate::Session::new(now, Arc::new(renamed()), Arc::new(NoModels));
    assert_eq!(report.migrated, []);
    session
}

/// Applies an edit by old names and by current ones: the document is the same, and so is the one after undo and
/// redo.
fn same_edit(old: Value, now: Value) {
    let run = |ops: &Value| {
        let mut s = session();
        let ops = serde_json::from_value(ops.clone()).expect("ops");
        let tx = crate::Transaction {
            ops,
            label: None,
            coalesce: None,
        };
        s.apply(tx, crate::Origin::Cli, None).expect("applied");
        let after = s.snapshot();
        s.undo(crate::Origin::Cli).expect("undone");
        assert_eq!(s.snapshot(), session().snapshot(), "undo of {old}");
        s.redo(crate::Origin::Cli).expect("redone");
        assert_eq!(s.snapshot(), after, "redo of {old}");
        after
    };
    let wanted = run(&now);
    assert_ne!(wanted, session().snapshot(), "{now} changes nothing");
    assert_eq!(run(&old), wanted, "{old}");
}

#[test]
fn add_node_takes_old_names() {
    same_edit(
        json!([{"op": "add_node", "scope": "root", "id": "n_c", "type": "acme.demo@1.0/Trim",
                "inputs": {"length": {"from": "n_a:clips"}, "values.0": {"value": 4}, "order": {"value": "left_to_right"}}}]),
        json!([{"op": "add_node", "scope": "root", "id": "n_c", "type": "acme.demo@1.1/TrimAudio",
                "inputs": {"frames": {"from": "n_a:segments"}, "parts.0": {"value": 4}, "order": {"value": "left_right"}}}]),
    );
}

#[test]
fn connect_and_disconnect_take_old_names() {
    same_edit(
        json!([{"op": "connect", "scope": "root", "from": "n_a:clips", "to": "n_b:values.0"}]),
        json!([{"op": "connect", "scope": "root", "from": "n_a:segments", "to": "n_b:parts.0"}]),
    );
    same_edit(
        json!([{"op": "disconnect", "scope": "root", "to": "n_b:length"}]),
        json!([{"op": "disconnect", "scope": "root", "to": "n_b:frames"}]),
    );
}

#[test]
fn set_and_reset_input_take_old_names() {
    same_edit(
        json!([{"op": "set_input", "scope": "root", "to": "n_a:count", "value": 9},
               {"op": "set_input", "scope": "root", "to": "n_b:order", "value": "left_to_right"}]),
        json!([{"op": "set_input", "scope": "root", "to": "n_a:frames", "value": 9},
               {"op": "set_input", "scope": "root", "to": "n_b:order", "value": "left_right"}]),
    );
    same_edit(
        json!([{"op": "reset_input", "scope": "root", "to": "n_a:length"}]),
        json!([{"op": "reset_input", "scope": "root", "to": "n_a:frames"}]),
    );
}

#[test]
fn insert_on_link_takes_old_names() {
    same_edit(
        json!([{"op": "insert_on_link", "scope": "root", "link": "n_b:length", "id": "n_c", "type": "acme.demo@1.1/Trim", "pos": [0.0, 0.0]}]),
        json!([{"op": "insert_on_link", "scope": "root", "link": "n_b:frames", "id": "n_c", "type": "acme.demo@1.1/TrimAudio", "pos": [0.0, 0.0]}]),
    );
}

#[test]
fn list_parts_take_old_names() {
    same_edit(
        json!([{"op": "add_variadic_port", "scope": "root", "id": "n_b", "port": "values"}]),
        json!([{"op": "add_variadic_port", "scope": "root", "id": "n_b", "port": "parts"}]),
    );
    same_edit(
        json!([{"op": "remove_variadic_port", "scope": "root", "to": "n_a:values.0"}]),
        json!([{"op": "remove_variadic_port", "scope": "root", "to": "n_a:parts.0"}]),
    );
}

#[test]
fn layout_edits_take_old_names() {
    same_edit(
        json!([{"op": "set_route", "scope": "root", "to": "n_b:length", "via": []},
               {"op": "set_node_layout", "scope": "root", "id": "n_a", "layout": {"pos": [5.0, 0.0], "rows": {"length": 50.0}}}]),
        json!([{"op": "set_route", "scope": "root", "to": "n_b:frames", "via": []},
               {"op": "set_node_layout", "scope": "root", "id": "n_a", "layout": {"pos": [5.0, 0.0], "rows": {"frames": 50.0}}}]),
    );
}

#[test]
fn recipe_and_subgraph_fields_take_old_names() {
    same_edit(
        json!([{"op": "expose_input", "input": {"name": "order", "type": "String", "default": "left_to_right", "bind": ["n_b:order"]}},
               {"op": "expose_output", "output": {"name": "first", "from": "n_a:clips"}}]),
        json!([{"op": "expose_input", "input": {"name": "order", "type": "String", "default": "left_right", "bind": ["n_b:order"]}},
               {"op": "expose_output", "output": {"name": "first", "from": "n_a:segments"}}]),
    );
    let interface = |port: &str| {
        json!([{"op": "set_subgraph_interface", "id": "sg_one", "inputs": [],
                "outputs": [{"name": "out", "type": "Int", "from": format!("n_a:{port}")}]}])
    };
    same_edit(interface("clips"), interface("segments"));
}

#[test]
fn change_node_version_takes_an_old_id() {
    let mut specs = renamed();
    let older = Specs::new(
        json!([{"id": "TrimAudio", "version": "1.0", "inputs": [{"name": "length", "ty": "Int"}]}]),
    );
    specs.0.extend(older.0);
    let old = doc(
        json!({"nodes": {"n_a": {"type": "acme.demo@1.0/TrimAudio", "inputs": {"length": {"value": 2}}}}}),
    );
    let (mut s, report) = crate::Session::new(old, Arc::new(specs), Arc::new(NoModels));
    assert_eq!(report.migrated, [], "its own version is installed");
    let ops = json!([{"op": "change_node_version", "scope": "root", "id": "n_a", "to": "acme.demo@1.1/Trim"}]);
    let tx = crate::Transaction {
        ops: serde_json::from_value(ops).expect("ops"),
        label: None,
        coalesce: None,
    };
    s.apply(tx, crate::Origin::Cli, None).expect("applied");
    assert_eq!(
        serde_json::to_value(&s.snapshot().nodes).expect("json"),
        json!({"n_a": {"type": "acme.demo@1.1/TrimAudio", "inputs": {"frames": {"value": 2}}}})
    );
}

#[test]
fn paste_takes_old_names() {
    let copied = |d: &GraphDoc| {
        let mut f = d.copy_fragment(&Scope::Root, &[NodeId::new("n_a"), NodeId::new("n_b")]);
        f.subgraphs.extend(d.subgraphs.clone());
        let inner = d.layout.0["sg_one"].clone();
        f.subgraph_layouts.insert(SubgraphId::new("sg_one"), inner);
        let mut v = serde_json::to_value(&f).expect("json");
        // Other ids than the document's, so that nothing is remapped at random.
        let text = v.to_string().replace("n_a", "n_x").replace("n_b", "n_y");
        v = serde_json::from_str(&text.replace("sg_one", "sg_two").replace("r_one", "r_two"))
            .expect("json");
        json!([{"op": "paste", "scope": "root", "fragment": v}])
    };
    same_edit(
        copied(&trims(
            "1.0/Trim",
            "length",
            "values",
            "left_to_right",
            "clips",
        )),
        copied(&trims(
            "1.1/TrimAudio",
            "frames",
            "parts",
            "left_right",
            "segments",
        )),
    );
}
