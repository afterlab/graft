//! The Undo History pane in a test window.

use super::parts_tests::{catalog, one, variadics};
use super::stage::Stage;
use crate::editor::copies;
use gpui_kit::TestAppContext;
use graft_graph::{EditOp, Scope, Transaction};
use graft_types::{FrameId, NodeTypeRef};

/// The open history is drawn from the edits where they are, and an edit with it open copies none of them either.
#[gpui_kit::test]
fn the_open_history_copies_no_edits(cx: &mut TestAppContext) {
    let ty: NodeTypeRef = variadics(&catalog())[0].0.clone();
    let mut stage = Stage::open(one(&ty, serde_json::json!({})), Some(catalog()), cx);
    let add = |stage: &mut Stage, n: usize| {
        stage.act(|v, _, cx| {
            let frame = serde_json::from_value(serde_json::json!({"rect": [4000, 4000, 300, 300], "title": "Old", "color": "label1"})).unwrap();
            let op = EditOp::AddFrame { scope: Scope::Root, id: Some(FrameId::new(format!("f_{n}"))), frame };
            v.transact(Transaction { ops: vec![op], label: Some(format!("Frame {n}")), coalesce: None }, cx).expect("the edit is taken");
        });
    };
    for n in 0..5 {
        add(&mut stage, n);
    }
    stage.act(|v, _, cx| {
        v.history_open = true;
        v.history_jump(true, 2, cx);
    });
    copies::HISTORY.with(|c| c.set(0));
    for _ in 0..3 {
        stage.settle();
    }
    add(&mut stage, 5);
    assert_eq!(copies::HISTORY.with(|c| c.get()), 0, "copies of the whole history");
}
