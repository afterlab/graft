//! The edits of one assistant's turn are one undo step.

use crate::*;
use graft_types::*;
use serde_json::json;
use std::sync::Arc;

struct NoSpecs;

impl SpecSource for NoSpecs {
    fn spec(&self, _: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        None
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

const AGENT: &str = "Graft Assistant";

fn session() -> Session {
    let node = json!({"type": "acme.demo@1.0/Blur", "inputs": {}});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "T"},
        "nodes": {"n_a": node, "n_b": node, "n_c": node}});
    let doc = GraphDoc::load(&doc.to_string()).expect("opens");
    Session::new(doc, Arc::new(NoSpecs), Arc::new(sources::NoModels)).0
}

fn title(s: &mut Session, node: &str, title: &str, origin: Origin, key: Option<&CoalesceKey>) {
    let op = json!({"op": "set_node_title", "scope": "root", "id": node, "title": title});
    let tx = Transaction {
        ops: vec![serde_json::from_value(op).expect("an op")],
        label: None,
        coalesce: key.cloned(),
    };
    s.apply(tx, origin, None).expect("applied");
}

fn agent(s: &mut Session, node: &str, text: &str, key: &CoalesceKey) {
    let origin = Origin::Mcp {
        client: AGENT.into(),
    };
    title(s, node, text, origin, Some(key));
}

#[test]
fn a_turn_is_one_step_across_clicks_on_the_canvas() {
    let mut s = session();
    let start = s.snapshot();
    let turn = CoalesceKey::turn("1");
    agent(&mut s, "n_a", "one", &turn);
    s.end_coalescing();
    s.select(SelectOp::Clear);
    agent(&mut s, "n_b", "two", &turn);
    s.end_coalescing();
    agent(&mut s, "n_a", "three", &turn);
    let end = s.snapshot();
    assert_eq!(s.history().undo.len(), 1);
    assert_eq!(s.history().turn(&turn), TurnEdits::Newest);

    s.undo(Origin::Ui).expect("undone");
    assert_eq!(s.snapshot(), start);
    assert_eq!(s.history().turn(&turn), TurnEdits::Undone);
    s.redo(Origin::Ui).expect("redone");
    assert_eq!(s.snapshot(), end);
    assert_eq!(s.history().turn(&turn), TurnEdits::Newest);

    // The next turn is a step of its own.
    agent(&mut s, "n_c", "four", &CoalesceKey::turn("2"));
    assert_eq!(s.history().undo.len(), 2);
    assert_eq!(s.history().turn(&turn), TurnEdits::Older);
}

#[test]
fn an_edit_by_the_user_splits_the_turn() {
    let mut s = session();
    let turn = CoalesceKey::turn("1");
    agent(&mut s, "n_a", "one", &turn);
    title(&mut s, "n_b", "mine", Origin::Ui, None);
    assert_eq!(s.history().turn(&turn), TurnEdits::Older);
    let mine = s.snapshot();
    agent(&mut s, "n_c", "two", &turn);
    assert_eq!(s.history().undo.len(), 3);
    s.undo(Origin::Ui).expect("undone");
    assert_eq!(s.snapshot(), mine, "the user's edit stays");
}

/// A model the turn downloaded is filled in by Graft between two of its edits.
#[test]
fn what_graft_fills_in_after_a_turn_belongs_to_it() {
    let mut s = session();
    let start = s.snapshot();
    let turn = CoalesceKey::turn("1");
    agent(&mut s, "n_a", "one", &turn);
    title(&mut s, "n_b", "model", Origin::System, None);
    agent(&mut s, "n_c", "two", &turn);
    assert_eq!(s.history().undo.len(), 1);
    s.undo(Origin::Ui).expect("undone");
    assert_eq!(s.snapshot(), start);

    // After an edit of the user's it is a step of its own, as before.
    title(&mut s, "n_a", "mine", Origin::Ui, None);
    title(&mut s, "n_b", "model", Origin::System, None);
    assert_eq!(s.history().undo.len(), 2);
}

/// The keys of sliders and fields keep their meaning: one gesture is one step, and a click ends it.
#[test]
fn a_gesture_still_ends_with_a_click() {
    let mut s = session();
    let drag = CoalesceKey("n_a:steps#1".into());
    title(&mut s, "n_a", "1", Origin::Ui, Some(&drag));
    title(&mut s, "n_a", "2", Origin::Ui, Some(&drag));
    assert_eq!(s.history().undo.len(), 1);
    s.end_coalescing();
    title(&mut s, "n_a", "3", Origin::Ui, Some(&drag));
    assert_eq!(s.history().undo.len(), 2);
}

/// A tab stayed marked as changed after Tidy Up was undone.
#[test]
fn undo_back_to_the_file_leaves_nothing_to_save() {
    let mut s = session();
    assert!(!s.is_dirty());
    title(&mut s, "n_a", "one", Origin::Ui, None);
    assert!(s.is_dirty());
    s.undo(Origin::Ui).expect("a step");
    assert!(!s.is_dirty(), "as it was opened");
    s.redo(Origin::Ui).expect("a step");
    assert!(s.is_dirty());
    s.mark_saved("/tmp/a.graft".into());
    s.undo(Origin::Ui).expect("a step");
    assert!(s.is_dirty(), "the file has the title");
    s.redo(Origin::Ui).expect("a step");
    assert!(!s.is_dirty(), "as it was saved");
    s.mark_unsaved();
    title(&mut s, "n_b", "two", Origin::Ui, None);
    s.undo(Origin::Ui).expect("a step");
    assert!(s.is_dirty(), "it is in no file");
}
