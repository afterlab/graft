//! Sessions and edits.
//!
//! `cargo run -p graft-graph --example edit_demo`: an agent-style transaction builds the SDXL contract
//! example from an empty document; undo-all / redo-all; one slider scrub is one history entry; selection
//! (agent `set_selection`, restored by undo); refusals with their messages; insert on link, variadic
//! ports, group / ungroup, copy / paste; the diagnostics the document can raise; declarative migrations.

#[path = "edit_demo/groups.rs"]
mod groups;
#[path = "edit_demo/inverts.rs"]
mod inverts;
#[path = "edit_demo/migrations.rs"]
mod migrations;
#[path = "edit_demo/selection_refusals.rs"]
mod selection_refusals;
#[path = "edit_demo/sessions.rs"]
mod sessions;
#[path = "support/mod.rs"]
mod support;

use graft_graph::*;
use graft_types::*;
use serde_json::{Value, json};

const SDXL: &str = include_str!("../../../docs/contracts/examples/sdxl-vpred-full.graft");

fn n(s: &str) -> NodeId {
    NodeId::new(s)
}
fn inp(node: &str, port: &str) -> InPortRef {
    InPortRef {
        node: n(node),
        port: PortName::new(port),
    }
}
fn out(node: &str, port: &str) -> OutPortRef {
    OutPortRef {
        node: n(node),
        port: PortName::new(port),
    }
}
fn tx(label: &str, ops: Vec<EditOp>) -> Transaction {
    Transaction {
        ops,
        label: Some(label.to_owned()),
        coalesce: None,
    }
}
fn ui() -> Origin {
    Origin::Ui
}
fn node_item(id: &str) -> Item {
    Item::Node(Scope::Root, n(id))
}
fn set(node: &str, port: &str, v: Value) -> EditOp {
    EditOp::SetInput {
        scope: Scope::Root,
        to: inp(node, port),
        value: v,
    }
}

fn banner(s: &str) {
    println!("\n== {s}");
}
fn j(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v).expect("json")
}
fn show_diag(d: &Diagnostic) {
    let at = match (&d.node, &d.port) {
        (Some(n), Some(p)) => format!("{n}:{p}"),
        (Some(n), None) => n.to_string(),
        _ => format!("[{}]", d.scope),
    };
    let fix = d
        .fix
        .as_ref()
        .map(|f| format!("  fix: {}", j(&f.ops)))
        .unwrap_or_default();
    println!(
        "   {:<7} {:<18} {:<14} {}{}",
        format!("{:?}", d.severity).to_lowercase(),
        d.code,
        at,
        d.message,
        fix
    );
}
fn refused(s: &mut Session, label: &str, t: Transaction) {
    let rev = s.revision();
    match s.apply(t, ui(), None) {
        Ok(_) => println!("   !! {label}: was accepted"),
        Err(e) => println!(
            "   refused  {label}\n            {e}\n            {}  (revision {rev} -> {}, document unchanged)",
            j(&e),
            s.revision()
        ),
    }
}
/// Applies one transaction, then checks undo returns the exact document and redo the exact result.
fn roundtrip(s: &mut Session, name: &str, ops: Vec<EditOp>) {
    let before = (*s.snapshot()).clone();
    match s.apply(tx(name, ops), ui(), None) {
        Err(e) => println!("   {name:<24} REFUSED: {e}"),
        Ok(a) => {
            let after = (*s.snapshot()).clone();
            s.undo(ui());
            let undone = *s.snapshot() == before;
            s.redo(ui());
            let redone = *s.snapshot() == after;
            s.undo(ui());
            println!(
                "   {name:<24} changed {:<5} inverse {:>2} ops  undo == before {undone:<5} redo == after {redone}",
                after != before,
                a.inverse.ops.len()
            );
        }
    }
}

fn cfg_of(s: &Session, node: &str) -> Value {
    match s
        .snapshot()
        .node(&Scope::Root, &n(node))
        .and_then(|x| x.inputs.get(&PortName::new("cfg")))
    {
        Some(Input::Const { value }) => value.clone(),
        _ => Value::Null,
    }
}

fn main() {
    let example = GraphDoc::load(SDXL).expect("example loads");
    let (mut s, report) = support::session(GraphDoc::new("empty"));
    println!(
        "fixture specs: {}; empty session loaded with {} diagnostics",
        support::Fixtures::load().len(),
        report.diagnostics.0.len()
    );
    // The viewport is never part of history: set it first so "empty" includes it.
    if let Some(viewport) = example
        .scope_layout(&Scope::Root)
        .and_then(|l| l.viewport.clone())
    {
        s.apply(
            tx(
                "Set viewport",
                vec![EditOp::SetViewport {
                    scope: Scope::Root,
                    viewport,
                }],
            ),
            ui(),
            None,
        )
        .expect("viewport");
        println!(
            "   set_viewport applied: revision {}, history entries {}, dirty {}",
            s.revision(),
            s.history().undo.len(),
            s.is_dirty()
        );
        // The Run count is kept like the viewport: in the document, never an undo step.
        let (undo, dirty) = (s.history().undo.len(), s.is_dirty());
        s.apply(
            tx("Run count", vec![EditOp::SetRunCount { count: 5 }]),
            ui(),
            None,
        )
        .expect("run count");
        let root = s
            .snapshot()
            .scope_layout(&Scope::Root)
            .and_then(|l| l.run_count);
        assert_eq!(
            (root, s.history().undo.len(), s.is_dirty()),
            (Some(5), undo, dirty)
        );
        for bad in [0, graft_graph::MAX_RUN_COUNT + 1] {
            assert!(
                s.apply(
                    tx("Run count", vec![EditOp::SetRunCount { count: bad }]),
                    ui(),
                    None
                )
                .is_err()
            );
        }
        s.apply(
            tx("Run count", vec![EditOp::SetRunCount { count: 1 }]),
            ui(),
            None,
        )
        .expect("run count 1");
        assert_eq!(
            s.snapshot()
                .scope_layout(&Scope::Root)
                .and_then(|l| l.run_count),
            None
        );
        println!(
            "   set_run_count: kept in the layout (5), 0 and 10000 refused, 1 clears it; never in history"
        );
    }
    sessions::run(&mut s, &example);
    selection_refusals::run(&mut s);
    groups::run(&mut s);
    migrations::run();
    inverts::run(&mut s);
}
