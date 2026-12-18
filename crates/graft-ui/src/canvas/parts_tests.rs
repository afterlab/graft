//! Inputs that take a list of parts (variadic ports), checked on every such input of every built-in node, so
//! a new node is covered the day it is added.

use super::model::{RowEdit, Side};
use super::palette::PendingLink;
use super::stage::Stage;
use crate::editor::{Catalog, Editor};
use gpui_kit::{TestAppContext, point, px};
use graft_graph::{EditOp, GraphDoc, Input, Item, Parts, Scope, SelectOp, Transaction};
use graft_types::{InPortRef, NodeId, NodeSpec, NodeTypeRef, OutPortRef, PortName, PortSpec, Type, TypeExpr};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn catalog() -> Arc<Catalog> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let packs: Vec<PathBuf> = std::fs::read_dir(root).unwrap().flatten().map(|p| p.path()).filter(|p| p.is_dir()).collect();
    let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
    assert!(problem.is_none(), "{problem:?}");
    Arc::new(catalog)
}

/// Every variadic input: the node type, its spec and the port.
pub(super) fn variadics(catalog: &Catalog) -> Vec<(NodeTypeRef, NodeSpec, PortSpec)> {
    let all: Vec<_> = catalog
        .entries()
        .iter()
        .flat_map(|e| e.spec.inputs.iter().filter(|p| p.variadic.is_some()).map(|p| (e.ty.clone(), (*e.spec).clone(), p.clone())))
        .collect();
    assert!(all.len() >= 12, "only {} list inputs found", all.len());
    all
}

/// A document with one node `n_node` of type `ty`.
pub(super) fn one(ty: &NodeTypeRef, inputs: serde_json::Value) -> GraphDoc {
    let mut doc = GraphDoc::new("Parts");
    let node = serde_json::json!({"type": ty, "inputs": inputs});
    doc.nodes.insert(NodeId::new("n_node"), serde_json::from_value(node).unwrap());
    doc
}

/// The names of the rows of `port` on the card of `n_node`.
pub(super) fn shown(editor: &Editor, port: &PortSpec) -> Vec<String> {
    let graph = super::project::project(editor, &HashSet::new(), &HashMap::new(), &[]);
    let node = graph.nodes.iter().find(|n| n.id.as_ref() == "n_node").unwrap();
    node.inputs.iter().filter(|r| r.port.adds().is_none()).map(|r| r.port.name.to_string()).filter(|n| PortName::new(n).base() == port.name.as_str()).collect()
}

fn numbered(port: &PortSpec, n: u32) -> Vec<String> {
    (0..n).map(|i| format!("{}.{i}", port.name)).collect()
}

#[test]
fn a_fresh_node_shows_its_first_parts_from_zero() {
    let catalog = catalog();
    for (ty, _, port) in variadics(&catalog) {
        let editor = Editor::new(one(&ty, serde_json::json!({})), catalog.clone());
        assert_eq!(shown(&editor, &port), numbered(&port, port.variadic.unwrap().min.max(1)), "{ty}");
    }
}

#[test]
fn one_filled_part_leaves_the_others_shown() {
    let catalog = catalog();
    for (ty, _, port) in variadics(&catalog) {
        let least = port.variadic.unwrap().min.max(1);
        let editor = Editor::new(one(&ty, serde_json::json!({format!("{}.0", port.name): {"value": null}})), catalog.clone());
        assert_eq!(shown(&editor, &port), numbered(&port, least), "{ty}");
        let editor = Editor::new(one(&ty, serde_json::json!({format!("{}.2", port.name): {"value": null}})), catalog.clone());
        assert_eq!(shown(&editor, &port), numbered(&port, 3), "{ty} with part 2 set");
    }
}

#[test]
fn every_save_node_has_a_folder_that_shows_where_it_saves() {
    use super::model::WidgetKind;
    let catalog = catalog();
    let saves: Vec<_> = catalog
        .entries()
        .iter()
        .filter(|e| e.spec.output_node && e.spec.inputs.iter().any(|p| matches!(p.name.as_str(), "filename_prefix" | "filename" | "folder")))
        .map(|e| e.ty.clone())
        .collect();
    assert!(saves.len() >= 14, "only {} save nodes found", saves.len());
    for ty in saves {
        let editor = Editor::new(one(&ty, serde_json::json!({})), catalog.clone());
        let mut graph = super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
        super::commit::show_save_folder(&mut graph, None, &editor);
        let row = graph.nodes[0].inputs.iter().find(|r| r.port.name.as_ref() == "folder");
        let row = row.unwrap_or_else(|| panic!("{ty} has no folder input"));
        // The merge nodes save to `merges` inside the outputs folder when it is empty.
        let want = if ty.to_string().ends_with("/MergeCheckpoints") || ty.to_string().ends_with("/BakeLoRA") { std::path::Path::new("Outputs folder").join("merges").display().to_string() } else { "Outputs folder".into() };
        assert!(matches!(&row.widget, Some(WidgetKind::Folder { usual }) if usual.as_ref() == want), "{ty}");
    }
}

#[test]
fn a_folder_a_node_reads_stands_for_no_outputs_folder() {
    use super::model::WidgetKind;
    use graft_types::WidgetHint;
    let catalog = catalog();
    let folder = |s: &NodeSpec| s.inputs.iter().find(|p| matches!(p.widget, Some(WidgetHint::Folder {}))).map(|p| p.name.clone());
    let reads: Vec<_> = catalog.entries().iter().filter(|e| !e.spec.output_node).filter_map(|e| Some((e.ty.clone(), folder(&e.spec)?))).collect();
    assert!(reads.iter().any(|(ty, _)| ty.to_string().ends_with("/LoadImagesFromFolder")), "Load images from folder has no folder input");
    for (ty, port) in reads {
        let editor = Editor::new(one(&ty, serde_json::json!({})), catalog.clone());
        let mut graph = super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
        super::commit::show_save_folder(&mut graph, None, &editor);
        let row = graph.nodes[0].inputs.iter().find(|r| r.port.name.as_ref() == port.as_str()).unwrap();
        assert!(matches!(&row.widget, Some(WidgetKind::Folder { usual }) if usual.is_empty()), "{ty}");
    }
}

#[test]
fn disconnecting_leaves_the_empty_part_in_place() {
    let catalog = catalog();
    for (ty, _, port) in variadics(&catalog) {
        let link = |i: u32| (format!("{}.{i}", port.name), serde_json::json!({"from": "n_src:value"}));
        let inputs: serde_json::Map<_, _> = (0..3).map(link).collect();
        let mut doc = one(&ty, inputs.into());
        let source: NodeTypeRef = "graft.std@1.0/Switch".parse().unwrap();
        doc.nodes.insert(NodeId::new("n_src"), one(&source, serde_json::json!({})).nodes[&NodeId::new("n_node")].clone());
        let mut editor = Editor::new(doc, catalog.clone());
        let to = InPortRef { node: NodeId::new("n_node"), port: PortName::new(format!("{}.2", port.name)) };
        let scope = editor.scope().clone();
        editor.apply(Transaction { ops: vec![EditOp::Disconnect { scope, to }], label: None, coalesce: None }).unwrap();
        assert_eq!(shown(&editor, &port), numbered(&port, 3), "{ty}");
        assert!(!matches!(editor.doc().nodes[&NodeId::new("n_node")].inputs.get(&PortName::new(format!("{}.2", port.name))), Some(Input::Link { .. })));
    }
}

// ----- in a drawn window -----

/// The node with its list filled from 0 to `n`: part `i` is wired to `n_s<i>`.
fn wired(ty: &NodeTypeRef, port: &PortSpec, n: u32) -> GraphDoc {
    let inputs: serde_json::Map<_, _> = (0..n).map(|i| (format!("{}.{i}", port.name), serde_json::json!({"from": format!("n_s{i}:value")}))).collect();
    let mut doc = one(ty, inputs.into());
    let source: NodeTypeRef = "graft.std@1.0/Switch".parse().unwrap();
    for i in 0..n {
        doc.nodes.insert(NodeId::new(format!("n_s{i}")), one(&source, serde_json::json!({})).nodes[&NodeId::new("n_node")].clone());
    }
    let mut places = serde_json::json!({"n_node": {"pos": [500.0, 0.0]}});
    for i in 0..n {
        places[format!("n_s{i}")] = serde_json::json!({"pos": [0.0, i as f32 * 160.0]});
    }
    doc.layout = serde_json::from_value(serde_json::json!({"root": {"nodes": places}})).unwrap();
    doc
}

fn inputs(stage: &Stage) -> serde_json::Value {
    serde_json::to_value(&stage.doc().nodes[&NodeId::new("n_node")].inputs).unwrap()
}

fn parts_shown(stage: &Stage, port: &PortSpec) -> Vec<String> {
    stage.rows("n_node", Side::Input).into_iter().filter(|n| PortName::new(n.as_str()).base() == port.name.as_str()).collect()
}

/// The "+" row's label, or none when the list is full.
fn plus(stage: &Stage, port: &PortSpec) -> Option<(u32, String)> {
    stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let node = &graph.nodes[graph.find("n_node").unwrap() as usize];
        let row = node.inputs.iter().rfind(|r| PortName::new(r.port.name.as_ref()).base() == port.name.as_str()).unwrap();
        match &row.port.edit {
            RowEdit::Add(label) => Some((PortName::new(row.port.name.as_ref()).variadic_index().unwrap(), label.to_string())),
            _ => None,
        }
    })
}

/// A click on the "+" row adds one part at a time up to the maximum, where the row is gone; undo and redo
/// take one step per part.
#[gpui_kit::test]
fn the_plus_row_adds_up_to_the_maximum(cx: &mut TestAppContext) {
    let catalog = catalog();
    let all = variadics(&catalog);
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, _, port) in all {
        let v = port.variadic.unwrap();
        stage.act(|view, _, cx| view.open_workflow(one(&ty, serde_json::json!({})), None, cx));
        stage.look([150.0, 250.0], 1.0);
        let least = v.min.max(1);
        let max = v.max.unwrap_or(u32::MAX);
        let most = max.min(least + 8);
        for n in least..most {
            let (at, label) = plus(&stage, &port).unwrap_or_else(|| panic!("{ty} has no + row at {n}"));
            assert_eq!(at, n, "{ty}");
            assert!(label.starts_with("Add "), "{ty}: {label}");
            let before = stage.doc();
            let row = stage.row("n_node", Side::Input, &format!("{}.{n}", port.name));
            // A tall card (HTTP request) has its list below the window's edge.
            stage.show(row);
            let line = stage.line(row);
            stage.click(line);
            assert!(inputs(&stage).get(format!("{}.{n}", port.name)).is_some(), "{ty}: a click on the + row adds part {n}");
            let after = stage.doc();
            stage.undo();
            assert_eq!(stage.doc(), before, "{ty}");
            stage.redo();
            assert_eq!(stage.doc(), after, "{ty}");
        }
        if max == most {
            assert_eq!(plus(&stage, &port), None, "{ty} is full");
            assert_eq!(parts_shown(&stage, &port).len() as u32, max, "{ty}");
        }
    }
}

/// Alt+A and Alt+Shift+A do the same for the selected node: its first list, or on a node with several the one
/// under the pointer (Pixal3D's views and their masks).
#[gpui_kit::test]
fn the_keyboard_adds_and_removes_parts(cx: &mut TestAppContext) {
    let catalog = catalog();
    let all = variadics(&catalog);
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, spec, port) in all {
        stage.act(|view, window, cx| {
            view.open_workflow(one(&ty, serde_json::json!({})), None, cx);
            view.select(SelectOp::Set(vec![Item::Node(Scope::Root, NodeId::new("n_node"))]), cx);
            window.focus(&view.focus, cx);
        });
        stage.look([150.0, 250.0], 1.0);
        let least = port.variadic.unwrap().min.max(1);
        let before = parts_shown(&stage, &port);
        let first = spec.inputs.iter().find(|p| p.variadic.is_some()).is_some_and(|p| p.name == port.name);
        if !first {
            let row = stage.row("n_node", Side::Input, &format!("{}.0", port.name));
            let line = stage.line(row);
            stage.hover(line);
        }
        stage.cx.simulate_keystrokes("alt-a");
        stage.settle();
        assert!(inputs(&stage).get(format!("{}.{least}", port.name)).is_some(), "{ty}: Alt+A adds part {least}");
        stage.cx.simulate_keystrokes("alt-shift-a");
        stage.settle();
        assert_eq!(parts_shown(&stage, &port), before, "{ty}: Alt+Shift+A takes it away");
        // The pointer is back on the empty canvas, off every list.
        stage.hover(point(px(2.0), px(2.0)));
    }
}

/// The x of a part takes it out: the ones after it move up with their wires, and one undo brings it back.
#[gpui_kit::test]
fn a_removed_part_lets_the_others_move_up(cx: &mut TestAppContext) {
    let catalog = catalog();
    let all = variadics(&catalog);
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, _, port) in all {
        let count = 4.min(port.variadic.unwrap().max.unwrap_or(4));
        stage.act(|view, _, cx| view.open_workflow(wired(&ty, &port, count), None, cx));
        stage.look([400.0, 250.0], 1.0);
        let before = stage.doc();
        let row = stage.row("n_node", Side::Input, &format!("{}.1", port.name));
        let line = stage.line(row);
        stage.hover(line);
        let cross = stage.cross(row);
        stage.click(cross);
        let left: Vec<u32> = (0..count).filter(|i| *i != 1).collect();
        let now = inputs(&stage);
        for (at, source) in left.iter().enumerate() {
            assert_eq!(now[format!("{}.{at}", port.name)], serde_json::json!({"from": format!("n_s{source}:value")}), "{ty} part {at}");
        }
        assert!(now.get(format!("{}.{}", port.name, count - 1)).is_none(), "{ty}");
        stage.undo();
        assert_eq!(stage.doc(), before, "{ty}");
    }
}

/// A wire dropped on the "+" row adds the part and connects it in one step.
#[gpui_kit::test]
fn a_wire_dropped_on_the_plus_row_adds_a_part(cx: &mut TestAppContext) {
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    let mut tried = 0;
    for (ty, _, port) in variadics(&catalog) {
        // A bare Switch gives any type.
        let v = port.variadic.unwrap();
        let mut doc = wired(&ty, &port, v.min.max(1));
        doc.nodes.insert(NodeId::new("n_extra"), doc.nodes[&NodeId::new("n_s0")].clone());
        let root = doc.layout.0.get_mut("root").unwrap();
        root.nodes.insert(NodeId::new("n_extra"), serde_json::from_value(serde_json::json!({"pos": [0.0, 420.0]})).unwrap());
        stage.act(|view, _, cx| view.open_workflow(doc, None, cx));
        stage.look([400.0, 250.0], 1.0);
        let before = stage.doc();
        let at = v.min.max(1);
        let source = stage.row("n_extra", Side::Output, "value");
        let to = stage.row("n_node", Side::Input, &format!("{}.{at}", port.name));
        let (from, line) = (stage.dot(source), stage.line(to));
        stage.drag(from, line);
        assert_eq!(inputs(&stage)[format!("{}.{at}", port.name)], serde_json::json!({"from": "n_extra:value"}), "{ty}");
        stage.undo();
        assert_eq!(stage.doc(), before, "{ty}: one step");
        tried += 1;
    }
    assert!(tried >= 12);
}

/// The node search offers these nodes for a dragged wire and connects it to the first part.
#[gpui_kit::test]
fn the_node_search_connects_the_first_part(cx: &mut TestAppContext) {
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, spec, port) in variadics(&catalog) {
        // A wire of the list's own type (any type: text).
        let wire = match &port.ty {
            TypeExpr::Concrete(t) => t.clone(),
            TypeExpr::ArchVar { ctor, .. } => format!("{ctor:?}<sdxl>").parse::<Type>().unwrap(),
            _ => "String".parse().unwrap(),
        };
        let source: NodeTypeRef = "graft.std@1.0/Switch".parse().unwrap();
        let mut doc = GraphDoc::new("Search");
        doc.nodes.insert(NodeId::new("n_src"), one(&source, serde_json::json!({})).nodes[&NodeId::new("n_node")].clone());
        stage.act(|view, _, cx| view.open_workflow(doc, None, cx));
        let from = OutPortRef { node: NodeId::new("n_src"), port: PortName::new("value") };
        let entry = catalog.entries().iter().find(|e| e.ty == ty).unwrap().clone();
        let link = PendingLink::FromOutput(from, Some(wire.clone()));
        assert!(stage.act(|v, window, cx| {
            v.open_palette(point(gpui_kit::px(300.0), gpui_kit::px(300.0)), Some(link.clone()), window, cx);
            v.palette.as_ref().unwrap().matches.iter().any(|&i| v.editor.catalog().entries()[i].ty == ty)
        }), "{ty} is offered for {wire}");
        stage.act(|v, window, cx| {
            v.close_palette(window, cx);
            v.add_from_palette(&entry, point(400.0, 0.0), Some(link), cx);
        });
        let doc = stage.doc();
        let (_, node) = doc.nodes.iter().find(|(id, _)| id.as_str() != "n_src").unwrap();
        // The wire goes to the first input of its type: the list, unless another input of the same type comes before.
        let linked: Vec<&PortName> = node.inputs.iter().filter(|(_, i)| matches!(i, Input::Link { .. })).map(|(p, _)| p).collect();
        let before = spec.inputs.iter().take_while(|p| p.name != port.name).any(|p| p.ty == port.ty && !p.const_only);
        if !before {
            assert_eq!(linked, [&PortName::new(format!("{}.0", port.name))], "{ty}");
        }
    }
}

/// Every list says what its parts are: no two rows of a card read the same, and a node that uses numbers
/// shows them.
#[test]
fn the_labels_tell_the_parts_apart() {
    let catalog = catalog();
    for (ty, _, port) in variadics(&catalog) {
        let inputs = serde_json::json!({format!("{}.2", port.name): {"value": null}});
        let editor = Editor::new(one(&ty, inputs), catalog.clone());
        let graph = super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
        let node = &graph.nodes[graph.find("n_node").unwrap() as usize];
        let mine: Vec<String> = node.inputs.iter().filter(|r| PortName::new(r.port.name.as_ref()).base() == port.name.as_str()).map(|r| r.port.label.to_string()).collect();
        let unique: HashSet<&String> = mine.iter().collect();
        assert_eq!(unique.len(), mine.len(), "{ty}: {mine:?}");
        for (i, label) in mine.iter().take(3).enumerate() {
            assert!(label.contains(&i.to_string()), "{ty}: part {i} is called {label}");
        }
    }
    let labels = |ty: &str, inputs: serde_json::Value| {
        let editor = Editor::new(one(&ty.parse().unwrap(), inputs), catalog.clone());
        let graph = super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
        graph.nodes[graph.find("n_node").unwrap() as usize].inputs.iter().filter(|r| r.port.name.contains('.') && !matches!(r.port.edit, RowEdit::Add(_))).map(|r| r.port.label.to_string()).collect::<Vec<_>>()
    };
    let empty = serde_json::json!({"value": null});
    assert_eq!(labels("graft.std@1.0/StringTemplate", serde_json::json!({"values.1": empty.clone()})), ["{0}", "{1}"]);
    assert_eq!(labels("graft.std@1.0/StringTemplate", serde_json::json!({"names": {"value": "subject, style"}, "values.1": empty.clone()})), ["{subject}", "{style}"]);
    assert_eq!(labels("graft.std@1.0/Switch", serde_json::json!({"values.1": empty})), ["Index 0", "Index 1"]);
}

/// A workflow saved by an earlier version, its parts numbered from 1, opens as it was saved.
#[gpui_kit::test]
fn parts_saved_from_one_stay_as_they_are(cx: &mut TestAppContext) {
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, _, port) in variadics(&catalog) {
        let mut doc = wired(&ty, &port, 2);
        let node = doc.nodes.get_mut(&NodeId::new("n_node")).unwrap();
        node.inputs = serde_json::from_value(serde_json::json!({
            format!("{}.1", port.name): {"from": "n_s0:value"}, format!("{}.2", port.name): {"from": "n_s1:value"},
        })).unwrap();
        stage.act(|view, _, cx| view.open_workflow(doc.clone(), None, cx));
        assert_eq!(stage.doc().nodes, doc.nodes, "{ty}");
        let rows = parts_shown(&stage, &port);
        assert_eq!(rows[..3], numbered(&port, 3), "{ty}: part 0 is shown, empty, before them");
        let editor = Editor::new(doc, catalog.clone());
        let d = editor.doc();
        let parts = Parts::of(&d.nodes[&NodeId::new("n_node")], &port).unwrap();
        assert!(parts.is_empty(0) && !parts.is_empty(1) && !parts.is_empty(2), "{ty}");
    }
}

/// Copies of a node keep their parts and numbers.
#[gpui_kit::test]
fn a_pasted_node_has_the_same_parts(cx: &mut TestAppContext) {
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, _, port) in variadics(&catalog) {
        let count = 3.min(port.variadic.unwrap().max.unwrap_or(3));
        stage.act(|view, _, cx| {
            view.open_workflow(wired(&ty, &port, count), None, cx);
            let all = view.editor.doc().nodes.keys().map(|id| Item::Node(Scope::Root, id.clone())).collect();
            view.select(SelectOp::Set(all), cx);
            view.copy(cx);
            view.paste(cx);
        });
        let doc = stage.doc();
        let copies: Vec<_> = doc.nodes.values().filter(|n| n.ty == ty && !n.inputs.is_empty()).map(|n| n.inputs.keys().cloned().collect::<Vec<_>>()).collect();
        assert_eq!(copies.len(), 2, "{ty}");
        assert_eq!(copies[0], copies[1], "{ty}");
    }
}

/// A node put on a wire takes it on its first free part: from the search, and dropped there as a card.
#[gpui_kit::test]
fn a_node_put_on_a_wire_takes_it_on_its_first_free_part(cx: &mut TestAppContext) {
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    let mut dropped = 0;
    for (ty, spec, port) in variadics(&catalog) {
        // Only where the list is the input a wire of any kind fits best.
        let first = spec.inputs.iter().find(|p| !p.const_only).unwrap();
        if first.name != port.name {
            continue;
        }
        let mut doc = one(&ty, serde_json::json!({format!("{}.0", port.name): {"value": null}}));
        let node = |ty: &str, inputs: serde_json::Value| one(&ty.parse().unwrap(), inputs).nodes[&NodeId::new("n_node")].clone();
        doc.nodes.insert(NodeId::new("n_src"), node("graft.std@1.0/Switch", serde_json::json!({})));
        doc.nodes.insert(NodeId::new("n_dst"), node("graft.std@1.0/PreviewAny", serde_json::json!({"value": {"from": "n_src:value"}})));
        let places = serde_json::json!({"n_src": {"pos": [0.0, 0.0]}, "n_dst": {"pos": [900.0, 0.0]}, "n_node": {"pos": [400.0, 500.0]}});
        doc.layout = serde_json::from_value(serde_json::json!({"root": {"nodes": places}})).unwrap();
        stage.act(|view, _, cx| view.open_workflow(doc, None, cx));
        let link = serde_json::json!({"from": "n_src:value"});

        let before = stage.doc();
        let to = InPortRef { node: NodeId::new("n_dst"), port: PortName::new("value") };
        let entry = catalog.entries().iter().find(|e| e.ty == ty).unwrap().clone();
        stage.act(|v, _, cx| v.add_from_palette(&entry, point(400.0, 0.0), Some(PendingLink::OnLink(to, None)), cx));
        let doc = stage.doc();
        let (_, new) = doc.nodes.iter().find(|(id, _)| !before.nodes.contains_key(*id)).unwrap_or_else(|| panic!("{ty} was not inserted"));
        assert_eq!(serde_json::to_value(&new.inputs[&PortName::new(format!("{}.0", port.name))]).unwrap(), link, "{ty} from the search");
        stage.undo();
        assert_eq!(stage.doc(), before, "{ty}: one step");

        let ops = stage.act(|v, _, _| {
            let graph = v.shared.graph.borrow();
            let (ix, wire) = (graph.find("n_node").unwrap(), 0);
            drop(graph);
            v.insert_ops(ix, wire)
        });
        let (ops, _) = ops.unwrap_or_else(|| panic!("{ty} does not fit on the wire"));
        stage.act(|v, _, cx| v.transact(Transaction { ops, label: None, coalesce: None }, cx));
        assert_eq!(inputs(&stage)[format!("{}.0", port.name)], link, "{ty} dropped on the wire");
        dropped += 1;
    }
    assert!(dropped >= 6, "only {dropped} nodes were put on a wire");
}

/// A card that grew has room for every row, one under the other.
#[gpui_kit::test]
fn a_grown_card_holds_all_its_rows(cx: &mut TestAppContext) {
    use super::geometry;
    let catalog = catalog();
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog.clone()), cx);
    for (ty, _, port) in variadics(&catalog) {
        let count = 7.min(port.variadic.unwrap().max.unwrap_or(7));
        stage.act(|view, _, cx| view.open_workflow(one(&ty, serde_json::json!({format!("{}.{}", port.name, count - 1): {"value": null}})), None, cx));
        stage.view.read_with(stage.cx, |v, _| {
            let graph = v.shared.graph.borrow();
            let node = &graph.nodes[graph.find("n_node").unwrap() as usize];
            let card = geometry::node_bounds(node);
            let mut under = card.origin.y;
            for (i, row) in node.inputs.iter().enumerate() {
                let Some(r) = geometry::row_rect(node, Side::Input, i) else { continue };
                assert!(r.origin.y + 0.01 >= under, "{ty}: {} lies over the row above it", row.port.name);
                under = r.origin.y + r.size.height;
                assert!(under <= card.origin.y + card.size.height + 0.01, "{ty}: {} is under the card", row.port.name);
            }
        });
    }
}
